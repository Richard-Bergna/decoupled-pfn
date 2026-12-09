"""Load the pretrained Dec-ICL / Tuned-ICL networks.

The released weight files are *deltas* on top of the public TabICL v2 regression
checkpoint. Fine-tuning only touched the last two ICL transformer blocks and the
new heads, so a release file stores just those tensors (about 20 MB instead of
about 120 MB); every other weight is taken from the TabICL checkpoint, which is
downloaded from the Hugging Face Hub on first use. That file is checked against
its SHA-256 before it is read, a fingerprint of the reused backbone weights is
verified after assembly, and the assembled model is bit-identical to the
training checkpoint.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn

from .models import DecoupledICLModel, TabICL, TunedICLModel

#: The TabICL checkpoint both models were fine-tuned from.
BASE_REPO_ID = "jingang/TabICL"
BASE_FILENAME = "tabicl-regressor-v2-20260212.ckpt"
BASE_REVISION = "4dcd344ece2c00be9e831fdd35bed57b5ad83e19"
BASE_SHA256 = "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"  # of the file, 114,324,594 bytes

DELTA_FORMAT = "decoupled-pfn/delta-v1"
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"

_MODELS = {
    "dec-icl": ("dec_icl.pt", DecoupledICLModel),
    "tuned-icl": ("tuned_icl.pt", TunedICLModel),
}

_CACHE: dict = {}

__all__ = ["load_model", "load_dec_icl", "load_tuned_icl", "available_models", "BaseCheckpointUnavailable"]


def available_models() -> list:
    return sorted(_MODELS)


def _resolve_device(device: Union[None, str, torch.device]) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _fingerprint(state_dict: dict, keys) -> str:
    """SHA-256 over the named tensors (name, dtype, shape and raw bytes)."""
    digest = hashlib.sha256()
    for key in sorted(keys):
        tensor = state_dict[key].detach().cpu().contiguous()
        digest.update(f"{key}|{tensor.dtype}|{tuple(tensor.shape)}|".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _file_sha256(path: Union[str, Path]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class BaseCheckpointUnavailable(RuntimeError):
    """The TabICL base checkpoint could not be found locally or downloaded."""


def _load_base_checkpoint(path: Union[None, str, Path]) -> dict:
    if path is None:
        from huggingface_hub import hf_hub_download

        try:
            path = hf_hub_download(repo_id=BASE_REPO_ID, filename=BASE_FILENAME, revision=BASE_REVISION)
        except Exception as err:
            raise BaseCheckpointUnavailable(
                f"Could not get the TabICL base checkpoint {BASE_FILENAME} (about 110 MB) from the Hugging Face "
                f"Hub repository {BASE_REPO_ID}: {type(err).__name__}. It is downloaded once and then read from "
                "the local Hugging Face cache. On a machine without internet access, download it elsewhere and "
                "pass base_checkpoint_path=... (to load_model, DecICL or TunedICL)."
            ) from err
    elif not Path(path).is_file():
        raise BaseCheckpointUnavailable(f"TabICL base checkpoint not found: {path}")
    # Integrity before deserialisation: only the exact published file is ever unpickled.
    if _file_sha256(path) != BASE_SHA256:
        raise RuntimeError(
            f"{path} is not the TabICL checkpoint these weights were fine-tuned from "
            f"({BASE_REPO_ID}/{BASE_FILENAME} @ {BASE_REVISION[:8]}): its SHA-256 differs from "
            f"{BASE_SHA256[:16]}... Refusing to read it."
        )
    return torch.load(path, map_location="cpu", weights_only=True)


def _build(name: str, checkpoint_path: Optional[Path], base_checkpoint_path) -> nn.Module:
    filename, model_cls = _MODELS[name]
    path = Path(checkpoint_path) if checkpoint_path is not None else WEIGHTS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Weight file not found: {path}. The release weights ship inside the package "
            f"(decoupled_pfn/weights/); reinstall it or pass checkpoint_path=..."
        )
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    base_ckpt = _load_base_checkpoint(base_checkpoint_path)
    base = TabICL(**base_ckpt["config"])

    # A full training checkpoint (as written by the training scripts) is also accepted.
    if "model_state_dict" in ckpt:
        model = model_cls(base)
        model.load_state_dict(ckpt["model_state_dict"])
        return model

    if ckpt.get("format") != DELTA_FORMAT or ckpt.get("model") != name:
        raise ValueError(
            f"{path} is not a '{name}' weight file (format={ckpt.get('format')!r}, model={ckpt.get('model')!r})."
        )

    base.load_state_dict(base_ckpt["state_dict"])
    model = model_cls(base, **ckpt["bins"])
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    accounted = set(ckpt["state_dict"]) | set(ckpt["frozen_keys"]) | set(ckpt["aliases"])
    if unexpected or accounted != set(model.state_dict()):
        raise RuntimeError(
            f"{path} does not match the {model_cls.__name__} architecture built by the installed "
            f"tabicl version (unexpected keys: {list(unexpected)[:3]}, unaccounted keys: "
            f"{sorted(set(model.state_dict()) ^ accounted)[:3]})."
        )
    if _fingerprint(model.state_dict(), ckpt["frozen_keys"]) != ckpt["base"]["fingerprint"]:
        raise RuntimeError(
            "The TabICL base checkpoint does not match the one these weights were fine-tuned from "
            f"({BASE_REPO_ID}/{BASE_FILENAME} @ {BASE_REVISION[:8]}); refusing to assemble a wrong model."
        )
    return model


def load_model(
    name: str = "dec-icl",
    device: Union[None, str, torch.device] = None,
    *,
    use_amp: Optional[bool] = None,
    checkpoint_path: Union[None, str, Path] = None,
    base_checkpoint_path: Union[None, str, Path] = None,
    cache: bool = True,
) -> nn.Module:
    """Return a pretrained network in eval mode.

    Parameters
    ----------
    name : ``"dec-icl"`` or ``"tuned-icl"``.
    device : torch device; default CUDA if available, else CPU.
    use_amp : mixed precision in TabICL's column / row stages. Default ``None``:
        on for CUDA (as in the paper's runs), off otherwise. ``False`` = float32.
    checkpoint_path : optional path to a weight file (a release delta file or a
        full training checkpoint) instead of the bundled one.
    base_checkpoint_path : optional local copy of the TabICL base checkpoint
        (``tabicl-regressor-v2-20260212.ckpt``); skips the Hugging Face download.
    cache : reuse an already loaded network (same arguments) within the process.
        The network is stateless across calls, so sharing is safe; pass ``False``
        for a private copy, e.g. to fine-tune it.

    Returns
    -------
    :class:`~decoupled_pfn.models.DecoupledICLModel` or
    :class:`~decoupled_pfn.models.TunedICLModel`. Inputs must be standardised;
    most users want :class:`decoupled_pfn.DecICL` / :class:`decoupled_pfn.TunedICL`.
    """
    key = name.lower().replace("_", "-")
    if key not in _MODELS:
        raise ValueError(f"Unknown model {name!r}; available: {available_models()}")
    device = _resolve_device(device)
    cache_key = (key, str(device), use_amp, str(checkpoint_path), str(base_checkpoint_path))
    if cache and cache_key in _CACHE:
        return _CACHE[cache_key]
    model = _build(key, checkpoint_path, base_checkpoint_path).to(device).eval()
    model.use_amp = use_amp
    for param in model.parameters():
        param.requires_grad_(False)
    if cache:
        _CACHE[cache_key] = model
    return model


def load_dec_icl(device=None, **kwargs) -> DecoupledICLModel:
    """Dec-ICL network (see :func:`load_model`)."""
    return load_model("dec-icl", device, **kwargs)


def load_tuned_icl(device=None, **kwargs) -> TunedICLModel:
    """Tuned-ICL network (see :func:`load_model`)."""
    return load_model("tuned-icl", device, **kwargs)
