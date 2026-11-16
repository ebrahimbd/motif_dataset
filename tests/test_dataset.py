import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from motif import MotifDataset


class MotifDatasetTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "annotation").mkdir()
        (self.root / "smplx").mkdir()
        self.joints = np.arange(3 * 55 * 3).reshape(3, 55, 3)
        np.savez(self.root / "smplx/00021.npz", joints=self.joints)
        pq.write_table(pa.Table.from_pylist([{
            "motion_id": "00021",
            "bvh_frames": 5,
            "bvh_fps": 60,
            "smplx_frames": 3,
            "smplx_fps": 30,
            "smplx_path": "smplx/00021.npz",
            "retarget_path": None,
        }]), self.root / "motion_index.parquet")
        pq.write_table(pa.Table.from_pylist([{
            "segment_id": "example",
            "motion_id": "00021",
            "start_frame": 1,
            "end_frame": 5,
            "captions": [{"text": "A person walks."}],
        }]), self.root / "annotation/test.parquet")
        self.dataset = MotifDataset(self.root)

    def test_selects_even_samples_in_half_open_bvh_interval(self):
        segment = self.dataset.annotations("test", motion_id="00021")[0]
        self.assertEqual(segment["captions"][0]["text"], "A person walks.")
        np.testing.assert_array_equal(
            self.dataset.load_smplx_joints("00021", segment=segment), self.joints[1:],
        )

    def test_loads_full_motion(self):
        np.testing.assert_array_equal(self.dataset.load_smplx_joints("00021"), self.joints)

    def test_preserves_id_and_reports_unavailable_retarget(self):
        with self.assertRaisesRegex(KeyError, "leading zeroes"):
            self.dataset.motion("21")
        with self.assertRaisesRegex(FileNotFoundError, "retarget is unavailable"):
            self.dataset.motion_path("00021", "retarget")
