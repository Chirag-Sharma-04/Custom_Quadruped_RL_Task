"""Give a trained rsl-rl checkpoint extra inputs, so training can continue after new observations
were added at the end of the policy/critic observation groups.

The new inputs get zero weights, so the grown network gives exactly the same outputs as the old
one until training starts using them. The Adam optimizer state is grown the same way (zeros), so
`--resume` works as usual.

    python grow_inputs.py old.pt new.pt --actor 1 --critic 1

Only appending works: the new columns go after the old ones.
"""

import argparse

import torch

parser = argparse.ArgumentParser()
parser.add_argument("src")
parser.add_argument("dst")
parser.add_argument("--actor", type=int, default=0, help="inputs to add to the actor")
parser.add_argument("--critic", type=int, default=0, help="inputs to add to the critic")
args = parser.parse_args()

ckpt = torch.load(args.src, map_location="cpu", weights_only=False)
opt = ckpt["optimizer_state_dict"]

# optimizer state is indexed by parameter position: actor params first, then critic
order = [("actor_state_dict", k) for k in ckpt["actor_state_dict"]] + [("critic_state_dict", k) for k in ckpt["critic_state_dict"]]
assert len(order) == len(opt["param_groups"][0]["params"]), "optimizer layout isn't what this script expects"


def pad(t, n):
    return torch.cat([t, torch.zeros(t.shape[0], n, dtype=t.dtype)], dim=1)


for part, extra in (("actor_state_dict", args.actor), ("critic_state_dict", args.critic)):
    if extra == 0:
        continue
    key = "mlp.0.weight"  # first layer: (hidden, inputs)
    old = ckpt[part][key]
    ckpt[part][key] = pad(old, extra)
    idx = order.index((part, key))
    state = opt["state"][idx]
    assert state["exp_avg"].shape == old.shape
    state["exp_avg"] = pad(state["exp_avg"], extra)
    state["exp_avg_sq"] = pad(state["exp_avg_sq"], extra)
    print(f"{part}: inputs {old.shape[1]} -> {ckpt[part][key].shape[1]}")

torch.save(ckpt, args.dst)
print("wrote", args.dst)
