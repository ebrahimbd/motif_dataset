"""Fit SMPL-X and cache only the joint transforms needed for browser skinning."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
from scipy.spatial.transform import Rotation
import smplx
from smplx.lbs import batch_rigid_transform
import torch


FIT_CACHE_VERSION = b"motif-smplx-rig-fit-1"


@dataclass(frozen=True)
class Rig:
    vertices: np.ndarray
    faces: np.ndarray
    joints: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class Animation:
    name: str
    wxyzs: np.ndarray
    positions: np.ndarray
    bounds_min: np.ndarray
    bounds_max: np.ndarray
    floor: float


def _initial_orientation(joints):
    # SMPL-X rest axes are left +X, up +Y, front +Z.
    left = joints[:, 1] - joints[:, 2]
    left[:, 1] = 0
    length = np.linalg.norm(left, axis=1)
    valid = length > 1e-6
    left[valid] /= length[valid, None]
    left[~valid] = (1, 0, 0)
    up = np.broadcast_to([0.0, 1.0, 0.0], left.shape)
    return Rotation.from_matrix(np.stack((left, up, np.cross(left, up)), axis=-1)).as_rotvec()


def _rotations(axis_angles):
    theta = axis_angles.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    axis = axis_angles / theta
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    cross = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1)
    cross = cross.reshape(*x.shape, 3, 3)
    identity = torch.eye(3, dtype=axis.dtype, device=axis.device)
    return identity + theta.sin()[..., None] * cross + (1 - theta.cos()[..., None]) * (cross @ cross)


class BodyFitter:
    def __init__(self, model_path, device):
        self.device = torch.device(device)
        if self.device.type == "cuda":
            index = self.device.index
            if not torch.cuda.is_available() or (index is not None and index >= torch.cuda.device_count()):
                raise ValueError(f"{self.device} is unavailable. Use --fit-device cpu.")
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.model = smplx.create(
            str(model_path), model_type="smplx", gender="neutral", use_pca=False,
            num_betas=10, flat_hand_mean=False, use_face_contour=False,
        ).to(self.device).eval().requires_grad_(False)
        self.rest = self.model.J_regressor @ self.model.v_template
        self.parents = self.model.parents[:22].tolist()

    def _joints(self, orientation, pose, translation):
        rotations = _rotations(torch.cat((orientation[:, None], pose.reshape(-1, 21, 3)), dim=1))
        global_rotations = [rotations[:, 0]]
        positions = [self.rest[0] + translation]
        for index, parent in enumerate(self.parents[1:], start=1):
            parent_rotation = global_rotations[parent]
            positions.append(positions[parent] + parent_rotation @ (self.rest[index] - self.rest[parent]))
            global_rotations.append(parent_rotation @ rotations[:, index])
        return torch.stack(positions, dim=1)

    def fit(self, name, joints):
        """Fit motion and return world-space bone poses in Y-up coordinates."""
        target = torch.as_tensor(joints, dtype=torch.float32, device=self.device)
        orientation = torch.tensor(_initial_orientation(joints), dtype=torch.float32,
                                   device=self.device, requires_grad=True)
        translation = (target[:, 0] - self.rest[0]).clone().requires_grad_()
        pose = torch.zeros((len(joints), 63), device=self.device)
        acceleration = target[2:] - 2 * target[1:-1] + target[:-2]

        # Fit the root first. Then fit body rotations with temporal regularization.
        for iterations, lr, full in ((150, 0.03, False), (700, 0.02, True)):
            parameters = [orientation, translation]
            if full:
                parameters.append(pose.requires_grad_())
            optimizer = torch.optim.Adam(parameters, lr=lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iterations, eta_min=lr * 0.05)
            for _ in range(iterations):
                optimizer.zero_grad(set_to_none=True)
                fitted = self._joints(orientation, pose, translation)
                loss = (fitted - target).square().sum(-1).mean()
                if len(joints) > 2:
                    accel = fitted[2:] - 2 * fitted[1:-1] + fitted[:-2]
                    loss = loss + 0.3 * (accel - acceleration).square().sum(-1).mean()
                if full:
                    loss = loss + 2e-4 * pose.square().sum(-1).mean()
                    if len(joints) > 1:
                        loss = loss + 2e-3 * (
                            pose.diff(dim=0).square().sum(-1).mean()
                            + orientation.diff(dim=0).square().sum(-1).mean()
                        )
                loss.backward()
                optimizer.step()
                scheduler.step()

        with torch.no_grad():
            fitted = self._joints(orientation, pose, translation)
            error_mm = float((fitted - target).norm(dim=-1).mean().item() * 1000)
            full_pose = self.model.pose_mean.reshape(1, -1, 3).repeat(len(joints), 1, 1)
            full_pose[:, 0] += orientation
            full_pose[:, 1:22] += pose.reshape(-1, 21, 3)
            positions, transforms = batch_rigid_transform(
                _rotations(full_pose), self.rest.expand(len(joints), -1, -1), self.model.parents,
            )
            positions = (positions + translation[:, None]).cpu().numpy()
            rotations = transforms[..., :3, :3].cpu().numpy()
            quats = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]]
            quats = quats.astype(np.float32).reshape(len(joints), -1, 4)

            # Get floor and camera bounds from the full SMPL-X result, without
            # retaining or sending its per-frame vertices.
            minima, maxima = [], []
            for start in range(0, len(joints), 32):
                frames = slice(start, start + 32)
                count = len(orientation[frames])
                zeros = lambda columns: torch.zeros((count, columns), device=self.device)
                result = self.model(
                    betas=zeros(10), global_orient=orientation[frames], body_pose=pose[frames],
                    transl=translation[frames], left_hand_pose=zeros(45), right_hand_pose=zeros(45),
                    jaw_pose=zeros(3), leye_pose=zeros(3), reye_pose=zeros(3), expression=zeros(10),
                )
                minima.append(result.vertices.amin(dim=1).cpu().numpy())
                maxima.append(result.vertices.amax(dim=1).cpu().numpy())
        minima = np.concatenate(minima)
        bounds_min = minima.min(axis=0)
        bounds_max = np.concatenate(maxima).max(axis=0)
        floor = float(np.percentile(minima[:, 1], 5))
        if not all(np.isfinite(values).all() for values in (positions, quats, bounds_min, bounds_max)):
            raise ValueError("SMPL-X fitting produced non-finite positions")
        print(f"{name}: mean body-joint fit error {error_mm:.1f} mm", flush=True)
        return Animation(name, quats, positions, bounds_min, bounds_max, floor)


def _load_cached(path, name, frames, bones):
    try:
        with np.load(path, allow_pickle=False) as cache:
            animation = Animation(name, cache["wxyzs"], cache["positions"], cache["bounds_min"],
                                  cache["bounds_max"], float(cache["floor"]))
        if (
            animation.wxyzs.shape == (frames, bones, 4)
            and animation.positions.shape == (frames, bones, 3)
            and animation.bounds_min.shape == animation.bounds_max.shape == (3,)
            and all(np.isfinite(value).all() for value in (
                animation.wxyzs, animation.positions, animation.bounds_min, animation.bounds_max, animation.floor,
            ))
        ):
            return animation
    except (OSError, ValueError, KeyError, BadZipFile):
        pass
    return None


def load_animations(motions, model_path, device, cache_dir):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_hash = hashlib.sha256()
    with Path(model_path).open("rb") as model:
        for block in iter(lambda: model.read(1024 * 1024), b""):
            model_hash.update(block)
    model_hash.update(FIT_CACHE_VERSION)
    with np.load(model_path, allow_pickle=False) as model:
        vertices = np.asarray(model["v_template"], dtype=np.float32)
        rest = np.asarray(model["J_regressor"], dtype=np.float32) @ vertices
        weights = np.asarray(model["weights"], dtype=np.float32)
        faces = model["f"]
    # Viser sends the four largest influences. Normalize those four so
    # the homogeneous skin transform keeps all vertices in place at rest.
    indices = np.argpartition(weights, -4, axis=1)[:, -4:]
    rows = np.arange(len(weights))[:, None]
    top_weights = weights[rows, indices]
    selected_weights = np.zeros_like(weights)
    selected_weights[rows, indices] = top_weights / top_weights.sum(axis=1, keepdims=True)
    rig = Rig(vertices, faces, rest, selected_weights)
    fitter = None
    animations = []
    for name, joints in motions:
        key = model_hash.copy()
        joints = np.ascontiguousarray(joints, dtype=np.float32)
        key.update(joints)
        cache_file = cache_dir / f"{key.hexdigest()}.npz"
        animation = _load_cached(cache_file, name, len(joints), len(rest))
        if animation is None:
            if fitter is None:
                fitter = BodyFitter(model_path, device)
            print(f"Fitting SMPL-X for {name} ({len(joints)} frames)…", flush=True)
            animation = fitter.fit(name, joints)
            with NamedTemporaryFile(dir=cache_dir, suffix=".npz", delete=False) as temporary:
                temporary_path = Path(temporary.name)
            try:
                np.savez(temporary_path, wxyzs=animation.wxyzs, positions=animation.positions,
                         bounds_min=animation.bounds_min, bounds_max=animation.bounds_max, floor=animation.floor)
                temporary_path.replace(cache_file)
            finally:
                temporary_path.unlink(missing_ok=True)
        animations.append(animation)
    return rig, animations
