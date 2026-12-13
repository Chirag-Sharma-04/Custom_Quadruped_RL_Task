"""Load the rsl-rl actor from a .pt checkpoint WITHOUT torch, and run it with numpy.

The checkpoint is a zip of a pickle plus raw float32 buffers. We unpickle with stub classes,
read each buffer with numpy, and keep only the actor's MLP (235 -> 512 -> 256 -> 128 -> 12, ELU).
"""
import collections
import pickle
import zipfile
from pathlib import Path

import numpy as np


class _Storage:
    def __init__(self, key, dtype):
        self.key, self.dtype = key, dtype


def _rebuild(storage, offset, size, stride, *rest):
    return ("tensor", storage, offset, tuple(size), tuple(stride))


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "_rebuild_tensor_v2":
            return _rebuild
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch" and name.endswith("Storage"):
            return name
        if module == "torch" and name == "Size":
            return tuple
        return lambda *a, **k: (module, name, a)

    def persistent_load(self, pid):
        return _Storage(pid[2], pid[1])


def load_actor_weights(pt_path):
    """Return {'w0','b0','w1','b1','w2','b2','w3','b3'} as float32 numpy arrays."""
    with zipfile.ZipFile(pt_path) as z:
        pkl = next(n for n in z.namelist() if n.endswith("data.pkl"))
        prefix = pkl[: -len("data.pkl")]
        ckpt = _Unpickler(z.open(pkl)).load()
        out = {}
        for i, layer in enumerate((0, 2, 4, 6)):
            for kind, tag in (("weight", "w"), ("bias", "b")):
                _, storage, offset, size, stride = ckpt["actor_state_dict"][f"mlp.{layer}.{kind}"]
                raw = np.frombuffer(z.read(f"{prefix}data/{storage.key}"), dtype=np.float32)
                n = int(np.prod(size))
                out[f"{tag}{i}"] = raw[offset: offset + n].reshape(size).copy()
    return out


class Actor:
    """Deterministic policy: the Gaussian mean (no sampling)."""

    def __init__(self, pt_path, cache=True):
        pt_path = Path(pt_path)
        cache_dir = Path(__file__).resolve().parent / ".cache"
        cache_dir.mkdir(exist_ok=True)
        npz = cache_dir / (pt_path.stem + "_actor.npz")
        if cache and npz.exists() and npz.stat().st_mtime >= pt_path.stat().st_mtime:
            w = dict(np.load(npz))
        else:
            w = load_actor_weights(pt_path)
            if cache:
                try:
                    np.savez(npz, **w)
                except OSError:
                    pass
        self.w = [(w[f"w{i}"], w[f"b{i}"]) for i in range(4)]
        self.n_obs = self.w[0][0].shape[1]

    def __call__(self, obs):
        x = np.asarray(obs, dtype=np.float32)
        for i, (w, b) in enumerate(self.w):
            x = w @ x + b
            if i < 3:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))  # ELU, alpha = 1
        return x


if __name__ == "__main__":
    import sys
    a = Actor(sys.argv[1], cache=False)
    print("obs dim", a.n_obs, "| zero-obs action:", np.round(a(np.zeros(a.n_obs)), 3))
