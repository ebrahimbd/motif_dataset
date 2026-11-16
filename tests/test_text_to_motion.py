import tempfile
import unittest
from pathlib import Path

import numpy as np

from motif.text_to_motion.data import resample, training_caption
from motif.text_to_motion.viewer import discover_runs, load_comparison, load_motion


class MotionIOTest(unittest.TestCase):
    def test_preserves_first_frame_and_mirrors_caption(self):
        joints = np.arange(12, dtype=np.float64).reshape(4, 1, 3)
        np.testing.assert_array_equal(resample(joints, 30)[0], joints[0])
        self.assertEqual(
            training_caption("A person raises their Left arm.", "segment", 0, False, True),
            "A person raises their Right arm.##0.0#0.0",
        )

    def test_viewer_accepts_models_with_different_lengths(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "comparison.npz"
            np.savez(
                path, fps=20, text="A person steps sideways.", up_axis="y",
                models=["motif", "humanml3d"], joints_motif=np.zeros((8, 22, 3)),
                joints_humanml3d=np.zeros((12, 22, 3)),
            )
            fps, text, motions = load_motion(path)
        self.assertEqual(fps, 20)
        self.assertEqual(text, "A person steps sideways.")
        self.assertEqual([(name, len(joints)) for name, joints in motions], [
            ("MOTIF", 8), ("HumanML3D", 12),
        ])

    def test_viewer_reads_separate_npzs_from_a_run_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for model, frames in (("motif", 8), ("humanml3d", 12)):
                np.savez(
                    root / f"gpt_vqmix_{model}.npz", fps=20, text="Step sideways.", up_axis="y",
                    models=[model], **{f"joints_{model}": np.zeros((frames, 22, 3))},
                )
            fps, text, motions = load_comparison([root])
            self.assertEqual(fps, 20)
            self.assertEqual(text, "Step sideways.")
            self.assertEqual([(name, len(joints)) for name, joints in motions], [
                ("MOTIF", 8), ("HumanML3D", 12),
            ])

    def test_viewer_discovers_only_visible_run_directories_with_motions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("waltz", "hop", ".hidden", "empty"):
                (root / name).mkdir()
                if name != "empty":
                    (root / name / "gpt_vqmix_motif.npz").touch()

            runs = discover_runs([root])
            self.assertEqual(list(runs.items()), [
                ("hop", [root / "hop"]),
                ("waltz", [root / "waltz"]),
            ])
            self.assertEqual(discover_runs([root / "hop"]), {})
            self.assertEqual(discover_runs([root / "hop" / "gpt_vqmix_motif.npz"]), {})
