"""Load released SMPL-X parameters and evaluate the sampled mesh geometry."""

from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation


# Stored joints are already in the Z-up capture frame. Parameters are still Y-up.
MODEL_TO_BVH = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float64)


@lru_cache(maxsize=8)
def _pelvis_rest(model_path):
    with np.load(model_path, allow_pickle=False) as model:
        return model["J_regressor"][0] @ model["v_template"]


def load(path, model_path):
    """Read a released neutral SMPL-X clip with zero shape and expression parameters."""
    with np.load(path, allow_pickle=False) as clip:
        root = clip["global_orient"]
        body = clip["body_pose"]
        hand = np.concatenate([clip["left_hand_pose"], clip["right_hand_pose"]], axis=1)
        translation = clip["transl"]
        joints = clip["joints"]

    pelvis = _pelvis_rest(model_path)
    root = (Rotation.from_matrix(MODEL_TO_BVH) * Rotation.from_rotvec(root)).as_rotvec()
    translation = (translation + pelvis) @ MODEL_TO_BVH.T - pelvis
    return {
        "root_orient": root.astype(np.float32),
        "pose_body": body,
        "pose_hand": hand,
        "trans": translation.astype(np.float32),
        "betas": np.zeros(10, dtype=np.float32),
        "joints": joints,
    }


class MeshModel:
    """Evaluate only the SMPL-X frames selected for rendering."""

    def __init__(self, model_path):
        import smplx
        import torch

        # smplx.create guesses the model type from the file name, so construct
        # SMPLX directly to accept licensed neutral model files at any path.
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = smplx.SMPLX(
            str(model_path), gender="neutral", use_pca=False, num_betas=10,
            flat_hand_mean=True, use_face_contour=False,
        ).to(self.device).eval()
        self.faces = self.model.faces.astype(np.int32)

    def _tensor(self, values):
        return self.torch.as_tensor(values, dtype=self.torch.float32, device=self.device)

    def geometry_frames(self, motion, frames):
        torch = self.torch
        n = len(frames)
        betas = self._tensor(motion["betas"]).reshape(1, -1).expand(n, -1)
        hand = self._tensor(motion["pose_hand"][frames])
        zero3 = torch.zeros(n, 3, device=self.device)
        with torch.inference_mode():
            result = self.model(
                betas=betas,
                global_orient=self._tensor(motion["root_orient"][frames]),
                body_pose=self._tensor(motion["pose_body"][frames]),
                left_hand_pose=hand[:, :45],
                right_hand_pose=hand[:, 45:],
                transl=self._tensor(motion["trans"][frames]),
                jaw_pose=zero3,
                leye_pose=zero3,
                reye_pose=zero3,
                expression=torch.zeros(n, 10, device=self.device),
            )
        vertices = result.vertices.cpu().numpy()
        joints = result.joints.cpu().numpy()
        return {int(frame): (v, j) for frame, v, j in zip(frames, vertices, joints)}
