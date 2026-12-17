"""Prepare features and resolve a local or Hugging Face HumanML3D snapshot."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory

import numpy as np

from motif import MotifDataset
from motif.dataset import SPLITS


HML_FILES = ("train.txt", "val.txt", "test.txt", "Mean.npy", "Std.npy")
HML_DIRS = ("new_joint_vecs", "texts")
SPLIT_FILES = {"train": "train.txt", "validation": "val.txt", "test": "test.txt"}
TO_YUP = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])


def feature_root(path):
    path = Path(path).expanduser().resolve()
    missing = [name for name in SPLIT_FILES.values() if not (path / name).is_file()]
    missing.extend(name for name in HML_DIRS if not (path / name).is_dir())
    if missing:
        raise ValueError(f"{path} is missing {', '.join(missing)}")
    return path


def humanml3d_root(path):
    path = feature_root(path)
    missing = [name for name in HML_FILES if not (path / name).is_file()]
    if missing:
        raise ValueError(f"{path} is missing {', '.join(missing)}")
    return path


def fetch_humanml3d(repo_id, *, revision=None, subdir="", local_files_only=False):
    from huggingface_hub import snapshot_download

    relative = PurePosixPath(subdir)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("--subdir must be relative to the Hub repository root")
    prefix = "" if str(relative) == "." else f"{relative}/"
    patterns = [prefix + name for name in HML_FILES]
    patterns.extend(prefix + name + "/*" for name in HML_DIRS)
    patterns.extend(prefix + f"{name}/000021.npy" for name in ("joints", "new_joints"))
    snapshot = snapshot_download(
        repo_id, repo_type="dataset", revision=revision, allow_patterns=patterns,
        local_files_only=local_files_only,
    )
    return humanml3d_root(Path(snapshot) / relative)


def fetch_main():
    parser = argparse.ArgumentParser(description="Locate a HumanML3D dataset snapshot on Hugging Face.")
    parser.add_argument("--repo-id", required=True, help="Dataset repo you are authorized to use")
    parser.add_argument("--revision", help="Dataset commit, tag or branch")
    parser.add_argument("--subdir", default="", help="HumanML3D directory inside the repo, if any")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    print(fetch_humanml3d(args.repo_id, revision=args.revision, subdir=args.subdir,
                           local_files_only=args.local_files_only))


def resample(joints, source_fps):
    t = np.arange(len(joints)) / source_fps
    u = np.arange(0, t[-1] + 1e-9, 1 / 20)
    i = np.minimum(np.searchsorted(t, u, side="right") - 1, len(joints) - 2)
    w = ((u - t[i]) * source_fps)[:, None, None]
    return joints[i] * (1 - w) + joints[i + 1] * w


def training_caption(text, sid, index, training, mirror):
    text = text.strip()
    if training and text.startswith("A person "):
        value = int(hashlib.sha256(f"{sid}/{index}".encode()).hexdigest()[:8], 16) / 16**8
        prefix = "A person" if value < 0.6 else "The person" if value < 0.8 else "Someone"
        text = prefix + text[len("A person"):]
    if mirror:
        def swap(match):
            word = match.group()
            replacement = "right" if word.lower() == "left" else "left"
            return replacement.capitalize() if word[0].isupper() else replacement
        text = re.sub(r"\b(left|right)\b", swap, text, flags=re.IGNORECASE)
    return f"{text}##0.0#0.0"


def prepare_motif(data_root, out, skeleton, limit=None):
    from ._vendor.humanml3d import motion

    dataset = MotifDataset(data_root)
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    motion.init_motion_globals(skeleton)
    with TemporaryDirectory(dir=out.parent, prefix=".motif-prepare-") as temporary:
        target = Path(temporary) / "features"
        for folder in HML_DIRS:
            (target / folder).mkdir(parents=True)
        counts = {}
        for split in SPLITS:
            groups = defaultdict(list)
            rows = dataset.annotations(split)
            for row in rows[:limit]:
                groups[row["motion_id"]].append(row)
            ids = []
            for mid, segments in groups.items():
                # Decompress each full SMPL-X motion once for all its segments.
                joints = dataset.load_smplx_joints(mid)[:, :22].astype(np.float64)
                fps = dataset.motion(mid)["smplx_fps"]
                for segment in segments:
                    sid = segment["segment_id"]
                    if not re.fullmatch(r"[A-Za-z0-9_-]+", sid):
                        raise ValueError(f"Invalid segment ID {sid!r}")
                    frames = dataset.smplx_frame_slice(mid, segment)
                    positions = resample(joints[frames], fps) @ TO_YUP
                    for mirror, samples in ((False, positions), (True, motion.swap_left_right(positions))):
                        name = "M" + sid if mirror else sid
                        features = motion.process_file(samples, 0.002)[0].astype(np.float32)
                        if not np.isfinite(features).all():
                            raise ValueError(f"Non-finite features for {name}")
                        np.save(target / "new_joint_vecs" / f"{name}.npy", features, allow_pickle=False)
                        lines = [training_caption(text, sid, i, split == "train", mirror)
                                 for i, text in enumerate(dataset.caption_texts(segment))]
                        (target / "texts" / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                        ids.append(name)
            (target / SPLIT_FILES[split]).write_text("\n".join(ids) + "\n", encoding="utf-8")
            counts[split] = len(ids)
            print(f"{split}: {len(ids):,} motions (including mirrors)", flush=True)
        (target / "manifest.json").write_text(json.dumps({
            "motions": counts, "skeleton_sha256": hashlib.sha256(Path(skeleton).read_bytes()).hexdigest(),
            "format": "HumanML3D, 22 joints, 263 features, 20 Hz",
        }, indent=2) + "\n", encoding="utf-8")
        target.rename(out)


def prepare_main():
    parser = argparse.ArgumentParser(description="Export MOTIF joint features and captions for training.")
    parser.add_argument("--data-root", required=True, type=Path)
    skeleton = parser.add_mutually_exclusive_group(required=True)
    skeleton.add_argument("--humanml3d-root", type=Path, help="Snapshot containing new_joints/000021.npy")
    skeleton.add_argument("--reference-joints", type=Path, help="Explicit HumanML3D target skeleton clip")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit-per-split", type=int, help="Only export the first N annotated segments of each split")
    args = parser.parse_args()
    if args.limit_per_split is not None and args.limit_per_split < 1:
        parser.error("--limit-per-split must be positive")
    reference = args.reference_joints
    if args.humanml3d_root is not None:
        root = humanml3d_root(args.humanml3d_root)
        reference = root / "joints/000021.npy"
        if not reference.is_file():
            reference = root / "new_joints/000021.npy"
    if not reference.is_file():
        parser.error(f"Reference skeleton does not exist: {reference}. Use --reference-joints to specify it.")
    prepare_motif(args.data_root, args.out, reference, args.limit_per_split)
