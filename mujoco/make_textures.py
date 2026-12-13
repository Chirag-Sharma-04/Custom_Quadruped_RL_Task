"""Procedural textures for the terrain course (no downloads): slab concrete floor, asphalt, cast
concrete, sand, earth, ballast gravel, sleeper wood, steel, and the sign boards.

Appearance only. Nothing here touches physics or the policy."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parent / "generated" / "textures"
SIZE = 1024
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def noise(size, scale, rng):
    """Value noise: random grid, bicubic-upsampled."""
    g = rng.random((scale, scale)).astype(np.float32)
    img = Image.fromarray((g * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def fbm(size, rng, octaves):
    total = sum(w for _, w in octaves)
    return sum(w * noise(size, s, rng) for s, w in octaves) / total


def save(name, rgb):
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(OUT / f"{name}.png")


def tint(gray, base, spread):
    return np.stack([base[i] + spread * (gray - 0.5) * 255 for i in range(3)], -1)


def concrete_slabs(rng, size=SIZE):
    """2 x 2 slabs with dark expansion joints, per-slab tone, hairline cracks, stains, grit."""
    base = fbm(size, rng, ((6, 0.30), (24, 0.25), (96, 0.25), (384, 0.20)))
    img = tint(base, (186, 187, 189), 0.20)
    half = size // 2
    for i in range(2):
        for j in range(2):
            img[i * half:(i + 1) * half, j * half:(j + 1) * half] *= 1.0 + rng.uniform(-0.02, 0.02)
    # large soft stains
    stain = noise(size, 5, rng)
    img *= (1.0 - 0.10 * np.clip(stain - 0.45, 0, 1) * 2)[..., None]
    # expansion joints (dark, 1.5% wide) + slightly lighter edge
    w = max(2, int(size * 0.007))
    for c in (0, half):
        for k in range(-w, w + 1):
            img[(c + k) % size, :] *= 0.62 + 0.38 * abs(k) / w
            img[:, (c + k) % size] *= 0.62 + 0.38 * abs(k) / w
    return img


def sign_board(text, name, color):
    img = Image.new("RGB", (768, 256), color)
    d = ImageDraw.Draw(img)
    d.rectangle([8, 8, 759, 247], outline=(245, 245, 245), width=8)
    f = ImageFont.truetype(FONT, 120 if len(text) < 9 else 92)
    box = d.textbbox((0, 0), text, font=f)
    d.text(((768 - box[2] + box[0]) / 2 - box[0], (256 - box[3] + box[1]) / 2 - box[1]), text, font=f,
           fill=(250, 250, 250))
    OUT.mkdir(parents=True, exist_ok=True)
    img.save(OUT / f"sign_{name}.png")
    img.transpose(Image.FLIP_LEFT_RIGHT).save(OUT / f"sign_{name}_m.png")  # for the board face seen from the other side


def main():
    rng = np.random.default_rng(7)
    save("floor", concrete_slabs(rng))
    # cast concrete for stairs / blocks: finer grain, faint form lines
    g = fbm(SIZE, rng, ((4, 0.2), (32, 0.3), (128, 0.25), (512, 0.25)))
    img = tint(g, (152, 153, 155), 0.24)
    lines = (np.sin(np.arange(SIZE) / SIZE * 2 * np.pi * 6)[None, :] > 0.985) * 14
    save("concrete", img - lines[..., None])
    # asphalt: dark binder with pale aggregate speckle
    g = fbm(SIZE, rng, ((8, 0.2), (64, 0.3), (256, 0.5)))
    spk = (noise(SIZE, 700, rng) > 0.84) * 38
    save("asphalt", tint(g, (78, 79, 82), 0.40) + spk[..., None])
    # sand: warm, soft ripples
    g = fbm(SIZE, rng, ((4, 0.35), (24, 0.35), (128, 0.30)))
    rip = np.sin((np.arange(SIZE)[:, None] / SIZE * 2 * np.pi * 14) + 4 * noise(SIZE, 6, rng)) * 6
    save("sand", tint(g, (176, 166, 148), 0.30) + rip[..., None])
    # earth / dry soil with pebbles
    g = fbm(SIZE, rng, ((6, 0.3), (48, 0.35), (200, 0.35)))
    peb = (noise(SIZE, 420, rng) > 0.88) * 30
    save("earth", tint(g, (128, 112, 94), 0.42) + peb[..., None])
    # ballast: many angular grey stones of varied tone
    s1, s2, s3 = noise(SIZE, 160, rng), noise(SIZE, 90, rng), noise(SIZE, 256, rng)
    g = 0.4 * s1 + 0.35 * s2 + 0.25 * s3
    tone = noise(SIZE, 40, rng)
    img = tint(g, (118, 116, 112), 0.95) * (0.88 + 0.24 * tone)[..., None]
    img[..., 0] += 6 * (s3 - 0.5)  # a little warm/cool variation between stones
    img[..., 2] -= 6 * (s3 - 0.5)
    save("gravel", img)
    # sleeper wood: grain along x, a few knots, weathered grey-brown
    grain = np.tile(noise(SIZE, 96, rng)[:, :1], (1, SIZE)) * 0.55 + 0.45 * noise(SIZE, 5, rng)
    grain += 0.25 * noise(SIZE, 300, rng)
    knots = noise(SIZE, 14, rng) > 0.93
    img = tint(grain / 1.25, (88, 70, 56), 0.50)
    img[knots] *= 0.7
    save("wood", img)
    # signs: one per tile type
    for name, text, col in (("flat", "FLAT", (36, 86, 62)), ("rough", "ROUGH", (36, 86, 62)),
                            ("waves", "WAVES", (36, 86, 62)), ("boxes", "BOXES", (36, 86, 62)),
                            ("slope_up", "SLOPE UP", (28, 70, 120)), ("slope_down", "SLOPE DOWN", (28, 70, 120)),
                            ("stairs_up", "STAIRS UP", (150, 96, 20)), ("stairs_down", "STAIRS DOWN", (150, 96, 20)),
                            ("railway", "RAILWAY", (130, 40, 36))):
        sign_board(text, name, col)


if __name__ == "__main__":
    main()
    print("textures written to", OUT)
