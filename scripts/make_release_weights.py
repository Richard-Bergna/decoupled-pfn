#!/usr/bin/env python3
"""Convert full training checkpoints into the compact release weight files.

Provenance script: this is how ``decoupled_pfn/weights/*.pt`` were produced. A
training checkpoint stores the whole model plus optimiser state (~160 MB). Most
of the backbone was frozen during fine-tuning and is bit-identical to the public
TabICL checkpoint, so the release file keeps only the tensors that differ.

    python scripts/make_release_weights.py \
        --dec-icl   /path/to/tabicl_decoupled_bar_gaussian_999bins_unfreeze2.pt \
        --tuned-icl /path/to/tuned_tabICL.pt

Each file is re-assembled through the public loader and compared tensor by
tensor with the training checkpoint before the script reports success.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decoupled_pfn import loading  # noqa: E402
from decoupled_pfn.models import BIN_MAX, BIN_MIN, NUM_BINS  # noqa: E402

ALIAS_PREFIXES = {"base.icl_predictor.decoder.": "y_head."}  # Tuned-ICL registers its head twice


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def convert(name: str, source: Path, out_dir: Path, base_ckpt: dict, base_path) -> Path:
    training = torch.load(source, map_location="cpu", weights_only=True)
    full = training["model_state_dict"]
    base_sd = base_ckpt["state_dict"]

    delta, frozen, aliases = {}, [], {}
    for key, tensor in full.items():
        base_key = key[len("base."):] if key.startswith("base.") else None
        if base_key in base_sd and torch.equal(tensor, base_sd[base_key]):
            frozen.append(key)
            continue
        alias = next((new + key[len(old):] for old, new in ALIAS_PREFIXES.items() if key.startswith(old)), None)
        if alias in full and torch.equal(tensor, full[alias]):
            aliases[key] = alias
            continue
        delta[key] = tensor.clone()

    out_path = out_dir / loading._MODELS[name][0]
    torch.save(
        {
            "format": loading.DELTA_FORMAT,
            "model": name,
            "state_dict": delta,
            "frozen_keys": sorted(frozen),
            "aliases": aliases,
            "bins": {"num_bins": NUM_BINS, "bin_min": BIN_MIN, "bin_max": BIN_MAX},
            "base": {
                "repo_id": loading.BASE_REPO_ID,
                "filename": loading.BASE_FILENAME,
                "revision": loading.BASE_REVISION,
                "fingerprint": loading._fingerprint(full, frozen),
            },
            "training": {
                "epoch": int(training["epoch"]),
                "global_step": int(training["global_step"]),
                "source_file": source.name,
                "source_sha256": file_sha256(source),
            },
        },
        out_path,
    )

    # Re-assemble through the public loader and compare with the training checkpoint.
    rebuilt = loading.load_model(
        name, "cpu", checkpoint_path=out_path, base_checkpoint_path=base_path, cache=False
    ).state_dict()
    assert set(rebuilt) == set(full), "state-dict keys differ"
    mismatched = [k for k in full if not torch.equal(rebuilt[k], full[k])]
    assert not mismatched, f"tensors differ: {mismatched[:5]}"

    n_delta = sum(t.numel() for t in delta.values())
    n_full = sum(t.numel() for t in full.values())
    print(
        f"[{name}] {source.name} (epoch {training['epoch']}, step {training['global_step']})\n"
        f"    kept {len(delta)} tensors / {n_delta / 1e6:.2f}M params, reused {len(frozen)} frozen TabICL tensors"
        f" ({len(aliases)} aliases); full model {n_full / 1e6:.2f}M params\n"
        f"    wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) -- rebuilt model is bit-identical"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dec-icl", type=Path, help="Dec-ICL training checkpoint")
    parser.add_argument("--tuned-icl", type=Path, help="Tuned-ICL training checkpoint")
    parser.add_argument("--base", type=Path, default=None, help="local TabICL base checkpoint (default: download)")
    parser.add_argument("--out-dir", type=Path, default=loading.WEIGHTS_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt = loading._load_base_checkpoint(args.base)
    for name, source in (("dec-icl", args.dec_icl), ("tuned-icl", args.tuned_icl)):
        if source is not None:
            convert(name, source, args.out_dir, base_ckpt, args.base)


if __name__ == "__main__":
    main()
