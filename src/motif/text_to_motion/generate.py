"""Generate named NPZ files for MOTIF and/or HumanML3D T2M-GPT."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ._vendor.humanml3d.motion import recover_from_ric
from .models import CODES, CONTEXT, FPS, JOINTS, load_clip, load_stats, load_weights, make_gpt, make_vq, resolve_device


GPT_FILES = {
    "motif": "gpt_vqmix_motif.pth",
    "humanml3d": "gpt_vqmix_humanml3d.pth",
}
VQ_FILE = "vqmix.pth"


def locate_weights(names, local, repo, revision, *, dataset_repo=False):
    needed = [VQ_FILE, "mean.npy", "std.npy", *(GPT_FILES[name] for name in names)]
    if local is None:
        from huggingface_hub import snapshot_download

        prefix = "weights/" if dataset_repo else ""
        snapshot = snapshot_download(
            repo, repo_type="dataset" if dataset_repo else "model", revision=revision,
            allow_patterns=[prefix + name for name in needed],
        )
        local = Path(snapshot) / prefix
    root = Path(local).expanduser()
    missing = [name for name in needed if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing from {root}: {', '.join(missing)}")
    return root


def save_outputs(out, arrays, names):
    """Save model-named files and honor explicit paths from the single-NPZ API."""
    out = Path(out)
    paths = {}
    prompt = str(arrays["text"]) + "\n"
    if out.suffix == ".npz":
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **arrays)
        print(out)
        if len(names) == 1:
            out.with_suffix(".txt").write_text(prompt, encoding="utf-8")
            return {names[0]: out}
        out = out.with_suffix("")
    out.mkdir(parents=True, exist_ok=True)
    metadata = {k: arrays[k] for k in ("text", "fps", "up_axis", "seed")}
    for name in names:
        path = out / Path(GPT_FILES[name]).with_suffix(".npz")
        joints_key = f"joints_{name}"
        np.savez_compressed(path, **metadata, models=np.array([name]), **{joints_key: arrays[joints_key]})
        print(path)
        paths[name] = path
    (out / "prompt.txt").write_text(prompt, encoding="utf-8")
    return paths


def sample_tokens(model, text_features, seed, max_tokens):
    rng = torch.Generator(device=text_features.device).manual_seed(seed)
    tokens = []
    for _ in range(max_tokens):
        logits = model(tokens, text_features)[0, -1].float()
        if isinstance(tokens, list):
            logits[CODES] = -torch.inf
        token = torch.multinomial(logits.softmax(dim=-1), 1, generator=rng).reshape(1, 1)
        if token.item() == CODES:
            break
        tokens = token if isinstance(tokens, list) else torch.cat((tokens, token), dim=1)
    return tokens


@torch.inference_mode()
def generate(text, names, root, out, device, seed, max_tokens, clip_cache=None):
    mean, std = (torch.from_numpy(x).to(device) for x in load_stats(root))
    encoder, tokenize = load_clip(device, clip_cache)
    encoded_text = encoder.encode_text(tokenize([text], truncate=True).to(device)).float()
    del encoder
    vq = load_weights(make_vq(), root / VQ_FILE, "net").to(device).eval()
    arrays = {"text": text, "fps": FPS, "up_axis": "y", "seed": seed, "models": np.array(names)}
    for name in names:
        gpt = load_weights(make_gpt(), root / GPT_FILES[name], "trans").to(device).eval()
        indices = sample_tokens(gpt, encoded_text, seed, max_tokens)
        features = vq.forward_decoder(indices)[0] * std + mean
        joints = recover_from_ric(features, JOINTS).cpu().numpy()
        if not np.isfinite(joints).all():
            raise ValueError(f"{name} generated non-finite joints")
        arrays[f"joints_{name}"] = joints
        del gpt
        print(f"{name}: {len(joints)} frames at {FPS} Hz")
    return save_outputs(out, arrays, names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-root", type=Path, help="Local MOTIF dataset containing weights/")
    source.add_argument("--dataset-repo", help="Hugging Face MOTIF Dataset repo ID")
    source.add_argument("--weights-dir", type=Path, help="Standalone local weight bundle")
    source.add_argument("--model-repo", help="Hugging Face model repo ID")
    parser.add_argument("--revision", help="Hugging Face commit, tag or branch")
    parser.add_argument("--model", choices=[*GPT_FILES, "both"], default="both")
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output directory for model-named NPZs")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--clip-cache", type=Path)
    parser.add_argument("--max-tokens", type=int, default=CONTEXT - 1)
    args = parser.parse_args()
    if not args.text.strip() or not 1 <= args.max_tokens < CONTEXT:
        parser.error(f"Provide a prompt and --max-tokens between 1 and {CONTEXT - 1}")
    names = list(GPT_FILES) if args.model == "both" else [args.model]
    local = args.data_root / "weights" if args.data_root is not None else args.weights_dir
    try:
        root = locate_weights(names, local, args.dataset_repo or args.model_repo, args.revision,
                              dataset_repo=args.dataset_repo is not None)
        generate(args.text, names, root, args.out, resolve_device(args.device),
                 args.seed, args.max_tokens, args.clip_cache)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
