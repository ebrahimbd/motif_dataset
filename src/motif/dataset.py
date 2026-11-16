"""Load MOTIF metadata and resolve motion files in a local dataset snapshot."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


SPLITS = ("train", "validation", "test")
MOTION_FORMATS = ("bvh", "smplx", "retarget")


class MotifDataset:
    def __init__(self, data_root: str | Path):
        self.root = Path(data_root).expanduser().resolve()
        index_path = self.root / "motion_index.parquet"
        if not index_path.is_file():
            raise FileNotFoundError(f"Expected motion_index.parquet at --data-root {self.root}")
        rows = pq.read_table(index_path).to_pylist()
        self._motions = {row["motion_id"]: row for row in rows}
        if len(self._motions) != len(rows):
            raise ValueError(f"Duplicate motion IDs in {index_path}")

    def motion(self, motion_id: str) -> dict:
        """Return the index row for a five-character motion ID."""
        try:
            return self._motions[motion_id].copy()
        except KeyError:
            raise KeyError(f"Unknown motion ID {motion_id!r}. Keep the leading zeroes.") from None

    def motion_path(self, motion_id: str, representation: str) -> Path:
        """Resolve a BVH, SMPL-X or retarget file from the motion index."""
        if representation not in MOTION_FORMATS:
            raise ValueError(f"Choose a motion format from {', '.join(MOTION_FORMATS)}")
        path = self.motion(motion_id)[f"{representation}_path"]
        if path is None:
            raise FileNotFoundError(f"{representation} is unavailable for motion {motion_id}")
        relative = Path(path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Expected a dataset-relative motion path, got {path!r}")
        result = self.root / relative
        if not result.is_file():
            raise FileNotFoundError(f"Motion file is missing: {result}")
        return result

    def annotations(self, split: str, motion_id: str | None = None) -> list[dict]:
        """Read captioned segments from a split, optionally filtered by motion."""
        if split not in SPLITS:
            raise ValueError(f"Choose a split from {', '.join(SPLITS)}")
        if motion_id is not None:
            self.motion(motion_id)
        filters = [("motion_id", "=", motion_id)] if motion_id is not None else None
        return pq.read_table(self.root / "annotation" / f"{split}.parquet", filters=filters).to_pylist()

    def smplx_frame_slice(self, motion_id: str, segment: dict) -> slice:
        """Map a half-open BVH interval to samples on its SMPL-X timeline."""
        row = self.motion(motion_id)
        start, end = segment["start_frame"], segment["end_frame"]
        if segment["motion_id"] != motion_id or not 0 <= start < end <= row["bvh_frames"]:
            raise ValueError(f"Invalid BVH frame range or motion ID for {motion_id}")
        if (
            row["bvh_fps"] != 2 * row["smplx_fps"]
            or row["smplx_frames"] != (row["bvh_frames"] + 1) // 2
        ):
            raise ValueError(f"Expected SMPL-X on even BVH frames for motion {motion_id}")
        return slice((start + 1) // 2, (end + 1) // 2)

    def load_smplx_joints(self, motion_id: str, *, segment: dict | None = None) -> np.ndarray:
        """Return full or segment-level SMPL-X joints in Z-up coordinates, in metres."""
        row = self.motion(motion_id)
        frames = slice(None) if segment is None else self.smplx_frame_slice(motion_id, segment)
        with np.load(self.motion_path(motion_id, "smplx"), allow_pickle=False) as clip:
            joints = clip["joints"]
        if joints.shape != (row["smplx_frames"], 55, 3):
            raise ValueError(f"SMPL-X joint shape does not match the index for motion {motion_id}")
        return joints[frames]
