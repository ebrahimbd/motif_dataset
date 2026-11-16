"""Architecture and weight IO compatible with the MOTIF T2M-GPT experiments."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ._vendor.t2mgpt.t2m_trans import Text2Motion_Transformer
from ._vendor.t2mgpt.vqvae import HumanVQVAE


FEATURES = 263
FPS = 20
JOINTS = 22
CODES = 512
STRIDE = 4
CONTEXT = 51


def make_vq():
    args = SimpleNamespace(dataname="t2m", quantizer="ema_reset", mu=0.99, beta=1.0, nb_code=CODES)
    return HumanVQVAE(args, CODES, 512, 512, 2, 2, 512, 3, 3, "relu", None)


def make_gpt():
    return Text2Motion_Transformer(
        num_vq=CODES, embed_dim=1024, clip_dim=512, block_size=CONTEXT,
        num_layers=9, n_head=16, drop_out_rate=0.1, fc_rate=4,
    )


def load_weights(model, filename, key):
    payload = torch.load(filename, map_location="cpu", weights_only=True)
    model.load_state_dict(payload[key], strict=True)
    return model


def load_clip(device, cache=None):
    import clip

    model, _ = clip.load("ViT-B/32", device=device, jit=False,
                         download_root=str(cache) if cache is not None else None)
    return model.eval().requires_grad_(False), clip.tokenize


def load_stats(folder):
    folder = Path(folder)
    mean, std = (np.load(folder / f"{name}.npy", allow_pickle=False).astype(np.float32)
                 for name in ("mean", "std"))
    if any(x.shape != (FEATURES,) or not np.isfinite(x).all() for x in (mean, std)) or np.any(std <= 0):
        raise ValueError(f"Invalid mean.npy/std.npy in {folder}")
    return mean, std


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu or a CUDA-enabled environment.")
    return device
