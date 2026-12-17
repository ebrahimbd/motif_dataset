"""Load MOTIF metadata and motion files from an extracted local release."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


SPLITS = ("train", "validation", "test")
MOTION_FORMATS = ("bvh", "smplx", "retarget")
RETARGET_METHODS = ("ours", "gmr", "omniretarget")
SMPLX_FPS = 30


class MotifDataset:
    def __init__(self, data_root: str | Path):
        self.root = Path(data_root).expanduser().resolve()
        index_path = self.root / "motions.parquet"
        self._released_layout = index_path.is_file()
        if not self._released_layout:
            index_path = self.root / "motion_index.parquet"
        if not index_path.is_file():
            raise FileNotFoundError(f"Expected motions.parquet at --data-root {self.root}")
        rows = pq.read_table(index_path).to_pylist()
        if self._released_layout:
            for row in rows:
                row.update(smplx_frames=row["frames"], smplx_fps=SMPLX_FPS)
        self._motions = {row["motion_id"]: row for row in rows}
        if len(self._motions) != len(rows):
            raise ValueError(f"Duplicate motion IDs in {index_path}")

    def motion(self, motion_id: str) -> dict:
        """Return the index row for a five-character motion ID."""
        try:
            return self._motions[motion_id].copy()
        except KeyError:
            raise KeyError(f"Unknown motion ID {motion_id!r}. Keep the leading zeroes.") from None

    def motion_path(
        self, motion_id: str, representation: str, *, method: str | None = None,
    ) -> Path:
        """Resolve an extracted motion file. The default released retarget is 'ours'."""
        if representation not in MOTION_FORMATS:
            raise ValueError(f"Choose a motion format from {', '.join(MOTION_FORMATS)}")
        row = self.motion(motion_id)
        if method is not None and (not self._released_layout or representation != "retarget"):
            raise ValueError("A retarget method applies only to released retarget motions")
        if self._released_layout:
            if len(motion_id) != 5 or not motion_id.isascii() or not motion_id.isdecimal():
                raise ValueError(f"Expected a five-digit motion ID, got {motion_id!r}")
            if representation == "retarget":
                method = "ours" if method is None else method
                if method not in RETARGET_METHODS:
                    raise ValueError(f"Choose a retarget method from {', '.join(RETARGET_METHODS)}")
                relative = Path("retarget", method, f"{motion_id}.npz")
            else:
                extension = ".bvh" if representation == "bvh" else ".npz"
                relative = Path(representation, motion_id + extension)
        else:
            path = row[f"{representation}_path"]
            if path is None:
                raise FileNotFoundError(f"{representation} is unavailable for motion {motion_id}")
            relative = Path(path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Expected a dataset-relative motion path, got {str(relative)!r}")
        result = self.root / relative
        if not result.is_file():
            raise FileNotFoundError(f"Motion file is missing: {result}")
        return result

    def annotations(self, split: str, motion_id: str | None = None) -> list[dict]:
        """Read captioned segments in the release's original schema."""
        if split not in SPLITS:
            raise ValueError(f"Choose a split from {', '.join(SPLITS)}")
        if motion_id is not None:
            self.motion(motion_id)
        filters = [("motion_id", "=", motion_id)] if motion_id is not None else None
        folder = "captions" if self._released_layout else "annotation"
        return pq.read_table(self.root / folder / f"{split}.parquet", filters=filters).to_pylist()

    @staticmethod
    def caption_texts(segment: dict) -> list[str]:
        """Return caption strings in release order from either schema."""
        return [caption if isinstance(caption, str) else caption["text"]
                for caption in segment["captions"]]

    def smplx_frame_slice(self, motion_id: str, segment: dict) -> slice:
        """Return the half-open SMPL-X frame interval of a captioned segment."""
        row = self.motion(motion_id)
        if self._released_layout:
            start, end = segment["start"], segment["end"]
            if segment["motion_id"] != motion_id or not 0 <= start < end <= row["smplx_frames"]:
                raise ValueError(f"Invalid SMPL-X frame range or motion ID for {motion_id}")
            return slice(start, end)

        # Legacy annotations index the 60 Hz BVH, with SMPL-X on its even frames.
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
