"""Train the shared VQ-VAE or one domain's GPT without an evaluation dependency."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from .data import feature_root, humanml3d_root
from .models import CODES, CONTEXT, FEATURES, FPS, STRIDE
from .models import load_clip, load_stats, load_weights, make_gpt, make_vq, resolve_device


RUNS = ("vqmix", "gpt_vqmix_humanml3d", "gpt_vqmix_motif")
WINDOW = 64
MASK_PROBABILITY = 0.5


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def motion_files(root, vq, limit):
    rows = []
    missing = 0
    for raw in (root / "train.txt").read_text().splitlines():
        mid = raw.strip()
        if not mid:
            continue
        if not re.fullmatch(r"[A-Za-z0-9_-]+", mid):
            raise ValueError(f"Invalid training ID {mid!r} in {root}")
        motion = root / "new_joint_vecs" / f"{mid}.npy"
        text = root / "texts" / f"{mid}.txt"
        if not motion.is_file() or (not vq and not text.is_file()):
            missing += 1
            continue
        array = np.load(motion, mmap_mode="r", allow_pickle=False)
        if array.ndim != 2 or array.shape[1] != FEATURES:
            raise ValueError(f"Expected (frames, {FEATURES}) in {motion}")
        frames = len(array)
        if (frames >= WINDOW if vq else 40 <= frames < 200):
            rows.append((motion, text, frames))
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"No eligible training motions in {root}")
    print(f"{root.name}: {len(rows):,} eligible train motions, {missing:,} missing files", flush=True)
    return rows


def normalized_motion(path, frames, stats):
    data = np.load(path, mmap_mode="r", allow_pickle=False)[frames].astype(np.float32)
    mean, std = stats
    return (data - mean) / std


def captions(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.rsplit("#", 3)
        if len(parts) != 4 or not parts[0].strip():
            continue
        try:
            start, end = map(float, parts[2:])
        except ValueError:
            continue
        start = 0.0 if np.isnan(start) else start
        end = 0.0 if np.isnan(end) else end
        if np.isfinite(start) and np.isfinite(end) and 0 <= start <= end:
            yield parts[0], int(start * FPS / STRIDE), int(end * FPS / STRIDE)


@torch.inference_mode()
def tokenize_motions(rows, vq, stats, device, seed):
    groups = defaultdict(list)
    for motion, text, frames in rows:
        groups[frames // STRIDE * STRIDE].append((motion, text, frames))
    rng = np.random.default_rng(seed)
    entries = []
    for length, group in sorted(groups.items()):
        for start in range(0, len(group), 64):
            batch = group[start:start + 64]
            motions = []
            for motion, _, frames in batch:
                offset = int(rng.integers(frames - length + 1))
                motions.append(normalized_motion(motion, slice(offset, offset + length), stats))
            codes = vq.encode(torch.from_numpy(np.stack(motions)).to(device)).cpu().numpy()
            for tokens, (_, text, _) in zip(codes, batch):
                whole = []
                for caption, begin, end in captions(text):
                    if begin == end:
                        if begin == 0:
                            whole.append(caption)
                    else:
                        excerpt = tokens[begin:end]
                        if len(excerpt):
                            entries.append((excerpt, [caption]))
                if whole:
                    entries.append((tokens, whole))
    if not entries:
        raise ValueError("No non-empty motion and caption pairs were found")
    print(f"Tokenized {len(entries):,} captioned training entries", flush=True)
    return entries


def vq_step(model, batch, rows, rng, stats, device):
    windows = []
    for i in batch:
        path, _, frames = rows[i]
        start = int(rng.integers(frames - WINDOW + 1))
        windows.append(normalized_motion(path, slice(start, start + WINDOW), stats))
    target = torch.from_numpy(np.stack(windows)).to(device)
    prediction, commitment, _ = model(target)
    reconstruction = F.smooth_l1_loss(prediction, target)
    joint_positions = F.smooth_l1_loss(prediction[..., 4:67], target[..., 4:67])
    return reconstruction + 0.02 * commitment + 0.5 * joint_positions


def gpt_step(model, batch, entries, rng, encoder, tokenize, device, bf16):
    prompts = []
    tokens = np.full((len(batch), CONTEXT), CODES + 1, dtype=np.int64)
    for i, item in enumerate(batch):
        motion, texts = entries[item]
        prompts.append(texts[int(rng.integers(len(texts)))])
        if len(motion) > 1 and rng.integers(3) == 0:
            motion = motion[1:] if rng.integers(2) else motion[:-1]
        tokens[i, :len(motion)] = motion
        tokens[i, len(motion)] = CODES
    target = torch.from_numpy(tokens).to(device)
    inputs = target[:, :-1]
    keep = torch.rand(inputs.shape, device=device) < MASK_PROBABILITY
    inputs = torch.where(keep, inputs, torch.randint_like(inputs, CODES))
    with torch.no_grad():
        text_features = encoder.encode_text(tokenize(prompts, truncate=True).to(device)).float()
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else nullcontext()
    with autocast:
        logits = model(inputs, text_features)
    loss = F.cross_entropy(logits.float().transpose(1, 2), target, ignore_index=CODES + 1, reduction="none")
    return (loss.sum(dim=1) / (target != CODES + 1).sum(dim=1)).mean()


def atomic_save(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_training(out, model, optimizer, scheduler, step, rng, config, vq, device):
    kind = "net" if vq else "trans"
    state = {
        kind: model.state_dict(), "step": step, "config": config,
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "data_rng": json.dumps(rng.bit_generator.state), "torch_rng": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state(device)
    if vq:
        quantizer = model.vqvae.quantizer
        state["vq_ema"] = {"sum": quantizer.code_sum, "count": quantizer.code_count}
    atomic_save(state, out / "checkpoint.pt")


def train(args):
    vq = args.run == "vqmix"
    device = resolve_device(args.device)
    if args.bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("--bf16 requires a CUDA device with bfloat16 support")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    stats = load_stats(args.normalization)
    roots = []
    if args.run != "gpt_vqmix_motif":
        if args.humanml3d_root is None:
            raise ValueError("--humanml3d-root is required for this run")
        roots.append(humanml3d_root(args.humanml3d_root))
    if args.run != "gpt_vqmix_humanml3d":
        if args.motif_features is None:
            raise ValueError("--motif-features is required for this run")
        roots.append(feature_root(args.motif_features))
    if not vq and args.vq is None:
        raise ValueError("--vq is required for GPT training")
    if vq and args.bf16:
        raise ValueError("--bf16 applies only to GPT training")

    batch_size = args.batch_size or (256 if vq else 128)
    lr = 2e-4 if vq else 1e-4
    milestone = max(1, args.steps * 2 // 3 if vq else args.steps // 2)
    warmup = min(1_000, args.steps // 10) if vq else 0
    out = args.out
    state_path = out / "checkpoint.pt"
    if args.resume != state_path.is_file():
        raise ValueError("Use --resume with an existing checkpoint, or choose a fresh --out")
    if not args.resume and out.exists() and any(out.iterdir()):
        raise ValueError(f"Choose an empty training output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)

    config = {
        "run": args.run, "steps": args.steps, "seed": args.seed, "batch_size": batch_size,
        "learning_rate": lr, "lr_milestone": milestone, "warmup": warmup, "bf16": args.bf16,
        "device_type": device.type,
        "max_motions": args.max_motions, "roots": [str(root) for root in roots],
        "train_split_sha256": [file_sha256(root / "train.txt") for root in roots],
        "normalization_sha256": [file_sha256(args.normalization / name) for name in ("mean.npy", "std.npy")],
        "vq_sha256": file_sha256(args.vq) if not vq else None,
    }
    rows = [row for root in roots for row in motion_files(root, vq, args.max_motions)]
    if vq:
        model = make_vq().to(device)
        entries = rows
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0)
    else:
        frozen_vq = load_weights(make_vq(), args.vq, "net").to(device).eval()
        entries = tokenize_motions(rows, frozen_vq, stats, device, args.seed)
        del frozen_vq
        encoder, tokenize = load_clip(device, args.clip_cache)
        model = make_gpt().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.5, 0.9), weight_decay=1e-6)

    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[milestone], gamma=0.05)
    start = 0
    kind = "net" if vq else "trans"
    if args.resume:
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Resume settings or training inputs differ from the saved run")
        model.load_state_dict(state[kind])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start = state["step"]
        rng.bit_generator.state = json.loads(state["data_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and "cuda_rng" in state:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        if vq:
            quantizer = model.vqvae.quantizer
            quantizer.init = True
            quantizer.code_sum = state["vq_ema"]["sum"].to(device)
            quantizer.code_count = state["vq_ema"]["count"].to(device)
        del state

    stop = min(args.steps, args.stop_after or args.steps)
    if start >= stop:
        raise ValueError(f"Checkpoint is already at step {start}; requested stop is {stop}")
    if len(entries) < batch_size:
        raise ValueError(f"Batch size {batch_size} exceeds {len(entries)} eligible entries")
    (out / "run.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"{args.run}: {device}, steps {start + 1}–{stop} of {args.steps}", flush=True)
    model.train()
    for step in range(start + 1, stop + 1):
        if warmup and step <= warmup:
            optimizer.param_groups[0]["lr"] = lr * step / warmup
        batch = rng.choice(len(entries), size=batch_size, replace=False)
        optimizer.zero_grad(set_to_none=True)
        if vq:
            loss = vq_step(model, batch, rows, rng, stats, device)
        else:
            loss = gpt_step(model, batch, entries, rng, encoder, tokenize, device, args.bf16)
        value = loss.item()
        if not np.isfinite(value):
            raise ValueError(f"Non-finite loss at step {step}")
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step == start + 1 or step % args.log_every == 0 or step == stop:
            print(f"step {step}: loss={value:.6f} lr={scheduler.get_last_lr()[0]:.3g}", flush=True)
        if step % args.save_every == 0 or step == stop:
            save_training(out, model, optimizer, scheduler, step, rng, config, vq, device)
    atomic_save({kind: model.state_dict()}, out / "weights.pth")
    print(out / "weights.pth", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=RUNS)
    parser.add_argument("--humanml3d-root", type=Path)
    parser.add_argument("--motif-features", type=Path)
    parser.add_argument("--normalization", required=True, type=Path, help="Directory with common mean.npy and std.npy")
    parser.add_argument("--vq", type=Path, help="Frozen vqmix weights for either GPT")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-motions", type=int, help="Cap eligible motions per dataset for a smoke test")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--clip-cache", type=Path)
    parser.add_argument("--bf16", action="store_true", help="Use bf16 autocast for the GPT forward pass")
    parser.add_argument("--save-every", type=int, default=10_000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--stop-after", type=int, help="Stop at this step and retain the full --steps schedule")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    values = (args.steps, args.batch_size, args.max_motions, args.save_every, args.log_every, args.stop_after)
    if any(value is not None and value < 1 for value in values):
        parser.error("Step counts, limits and batch size must be positive")
    try:
        train(args)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
