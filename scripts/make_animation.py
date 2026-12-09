#!/usr/bin/env python3
"""The animation in the README: Dec-ICL's two uncertainties while training data arrive.

    python scripts/make_animation.py

First the 200 points of the quick-start problem arrive in random order, then 30
more points fill the hole in the data. Every frame is a new fit and prediction
on the data shown; nothing is trained. Writes figures/quickstart.gif (about 15
seconds on a CPU).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from decoupled_pfn import DecICL  # noqa: E402
from decoupled_pfn.toy import gap_regression  # noqa: E402

EPISTEMIC, ALEATORIC, TOTAL = "#257de0", "#f47230", "#00b894"
HOLE = (-1.2, 0.2)


def stages(toy, seed):
    """The training set of each frame: (X, y, caption, seconds on screen)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(toy.y))
    for n in (5, 10, 20, 40, 80, 140, 200):
        shown = np.sort(order[:n])
        yield toy.X[shown], toy.y[shown], f"{n} training points", 2.5 if n == 200 else 0.9
    x_new = rng.uniform(*HOLE, 30)
    y_new = toy.f(x_new) + toy.noise_std(x_new) * rng.standard_normal(30)
    for m in (5, 10, 20, 30):
        X, y = np.vstack([toy.X, x_new[:m, None]]), np.concatenate([toy.y, y_new[:m]])
        yield X, y, f"200 training points, and {m} more in the hole", 3.0 if m == 30 else 0.9


def draw(model, X, y, toy, x, caption, dpi):
    """One frame as an RGB image."""
    p = model.fit(X, y).predict_uncertainty(x[:, None])
    fig, (top, bottom) = plt.subplots(2, sharex=True, figsize=(8, 5), dpi=dpi)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.1, hspace=0.12)

    top.set_title(caption, loc="left", fontsize=11, fontweight="bold")
    top.fill_between(x, p.mean - 2 * p.total_std, p.mean + 2 * p.total_std, color=TOTAL, alpha=0.3, label="± 2 total std")
    top.plot(x, toy.f(x), color="gray", linestyle="--", linewidth=1, label="true function")
    top.plot(x, p.mean, color="black", label="prediction")
    top.scatter(X[:, 0], y, s=7, color="gray", zorder=3, label="training data")
    top.set_ylim(-4.2, 5.2)
    top.set_ylabel("y")
    top.legend(loc="upper left", ncol=4, fontsize=8.5, frameon=False, columnspacing=1.0, handlelength=1.6)

    bottom.plot(x, p.epistemic_std, color=EPISTEMIC, label="epistemic std: what the model does not know")
    bottom.plot(x, p.aleatoric_std, color=ALEATORIC, label="aleatoric std: the noise in the data")
    bottom.plot(x, toy.noise_std(x), color="gray", linestyle="--", linewidth=1, label="true noise std")
    bottom.set_ylim(0, 2.3)
    bottom.set_xlim(x[0], x[-1])
    bottom.set_xlabel("x")
    bottom.set_ylabel("standard deviation")
    bottom.legend(loc="upper left", ncol=3, fontsize=8.5, frameon=False, columnspacing=1.0, handlelength=1.6)

    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    plt.close(fig)
    return image


def to_palette(frame, palette):
    """Give every pixel its nearest palette colour. (Pillow's own mapping is approximate:
    it turns a white background into a near-white one.)"""
    pixels, inverse = np.unique(np.asarray(frame).reshape(-1, 3), axis=0, return_inverse=True)
    distance = ((pixels[:, None, :].astype(int) - palette[None, :, :].astype(int)) ** 2).sum(axis=-1)
    indices = distance.argmin(axis=1).astype(np.uint8)[inverse.reshape(-1)]
    image = Image.fromarray(indices.reshape(frame.size[1], frame.size[0]), "P")
    image.putpalette(palette.tobytes())
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default=None, help="torch device (default: cuda if available, else cpu)")
    parser.add_argument("--seed", type=int, default=0, help="order in which the points arrive")
    parser.add_argument("--dpi", type=int, default=90, help="90 gives a 720 x 450 animation")
    parser.add_argument("--out", default=str(ROOT / "figures" / "quickstart.gif"))
    parser.add_argument("--frames-dir", default=None, help="also save every frame as a PNG in this directory")
    args = parser.parse_args()

    toy = gap_regression()
    x = np.linspace(-5.5, 5.5, 300)
    model = DecICL(device=args.device)
    for folder in (Path(args.out).parent, *([Path(args.frames_dir)] if args.frames_dir else [])):
        folder.mkdir(parents=True, exist_ok=True)
    frames, seconds = [], []
    for X, y, caption, duration in stages(toy, args.seed):
        frames.append(draw(model, X, y, toy, x, caption, args.dpi))
        seconds.append(duration)
        print(caption, flush=True)
        if args.frames_dir:
            frames[-1].save(Path(args.frames_dir) / f"frame{len(frames) - 1:02d}.png")

    # One palette for all frames, so that colours do not flicker between them.
    palette = np.array(frames[-1].quantize(colors=128).getpalette(), dtype=np.uint8).reshape(-1, 3)
    frames = [to_palette(frame, palette) for frame in frames]
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=[int(1000 * s) for s in seconds], loop=0)
    print(f"saved {args.out} ({len(frames)} frames, {Path(args.out).stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
