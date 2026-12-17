"""Create the body strip, hand close-ups and pelvis-path image for captioning."""

import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import smplx_motion
from .measurements import FPS, PELVIS, facing, floor_height


BODY_RGB = (200, 200, 206)
HAND_RGB = {"left": (55, 105, 225), "right": (220, 65, 55)}
BG = (250, 250, 250)
# SMPL-X joints: wrist, index1, middle1, pinky1 for each hand.
HAND_JOINTS = {"left": (20, 25, 28, 31), "right": (21, 40, 43, 46)}
HAND_WEIGHT_JOINTS = {"left": [20] + list(range(25, 40)), "right": [21] + list(range(40, 55))}


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def look_at(eye, target, up=(0, 0, 1)):
    z = np.asarray(eye, float) - target
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([x, np.cross(z, x), z], 1)
    pose[:3, 3] = eye
    return pose


class Scene:
    """One offscreen pyrender scene reused for all views."""

    def __init__(self, model):
        if sys.platform.startswith("linux"):
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        import pyrender
        import trimesh

        self.pyrender, self.trimesh = pyrender, trimesh
        self.faces = model.faces
        weights = model.model.lbs_weights.detach().cpu().numpy()
        self.colors = np.tile([*BODY_RGB, 255], (weights.shape[0], 1)).astype(np.uint8)
        self.hand_faces = {}
        for side, joints in HAND_WEIGHT_JOINTS.items():
            mask = weights[:, joints].sum(1) > 0.3
            self.colors[mask, :3] = HAND_RGB[side]
            self.hand_faces[side] = self.faces[np.all(mask[self.faces], axis=1)]
        self.scene = pyrender.Scene(bg_color=[*(c / 255 for c in BG), 1.0], ambient_light=[0.45] * 3)
        self.camera = pyrender.OrthographicCamera(xmag=1, ymag=1, znear=0.01, zfar=100)
        self.cam_node = self.scene.add(self.camera)
        self.light = self.scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=2.5))
        self.renderer = pyrender.OffscreenRenderer(256, 256)
        self.mesh_node = None
        self.floor_nodes = []

    def set_floor(self, center, z, extent=12, step=0.5):
        for node in self.floor_nodes:
            self.scene.remove_node(node)
        self.floor_nodes = []
        x0, y0 = np.round(center[:2] / step) * step - extent / 2
        for i in range(int(extent / step) + 1):
            for axis in (0, 1):
                size = [extent, 0.006, 0.002] if axis == 0 else [0.006, extent, 0.002]
                box = self.trimesh.creation.box(size)
                box.visual.face_colors = [215, 215, 220, 255]
                box.apply_translation([x0 + extent / 2, y0 + i * step, z] if axis == 0
                                      else [x0 + i * step, y0 + extent / 2, z])
                self.floor_nodes.append(self.scene.add(self.pyrender.Mesh.from_trimesh(box, smooth=False)))

    def show_floor(self, visible):
        for node in self.floor_nodes:
            node.mesh.is_visible = visible

    def render(self, vertices, pose, half_height, size, faces=None):
        if self.mesh_node is not None:
            self.scene.remove_node(self.mesh_node)
        faces = self.faces if faces is None else faces
        mesh = self.trimesh.Trimesh(vertices, faces, process=False)
        mesh.visual.vertex_colors = self.colors
        self.mesh_node = self.scene.add(self.pyrender.Mesh.from_trimesh(mesh, smooth=True))
        w, h = size
        self.camera.ymag = half_height
        self.camera.xmag = half_height * w / h
        self.scene.set_pose(self.cam_node, pose)
        self.scene.set_pose(self.light, pose)
        self.renderer.viewport_width, self.renderer.viewport_height = w, h
        return self.renderer.render(self.scene)[0]


def follow_cameras(verts, joints, fwds, azimuth_deg=35, elevation_deg=15, aspect=0.75, margin=1.15):
    """Same scale for every pose; each camera is centred on that pose's pelvis and aimed from
    azimuth_deg to the actor's right of that pose's facing (fwds: one facing per pose)."""
    a, e = np.radians(azimuth_deg), np.radians(elevation_deg)
    zs = np.concatenate(verts)[:, 2]
    zc = (zs.min() + zs.max()) / 2
    poses, half = [], 0.0
    for v, j, fwd in zip(verts, joints, fwds):
        left = np.cross([0, 0, 1], fwd)
        direction = np.cos(e) * (np.cos(a) * fwd - np.sin(a) * left) + np.array([0, 0, np.sin(e)])
        center = np.array([j[PELVIS, 0], j[PELVIS, 1], zc])
        pose = look_at(center + direction * 10, center)
        local = (v - pose[:3, 3]) @ pose[:3, :3]
        half = max(half, np.abs(local[:, 1]).max(), np.abs(local[:, 0]).max() / aspect)
        poses.append(pose)
    return poses, half * margin


def hand_camera(joints, verts_hand, side):
    """Camera facing the palm, fingers pointing up in the image."""
    wrist, index1, middle1, pinky1 = (joints[i] for i in HAND_JOINTS[side])
    up = middle1 - wrist
    up /= np.linalg.norm(up)
    normal = np.cross(index1 - wrist, pinky1 - wrist)
    normal = normal if side == "right" else -normal
    normal /= np.linalg.norm(normal)
    center = verts_hand.mean(0)
    return look_at(center + normal * 2, center, up=up)


def label(img, text, size=14, xy=(6, 4)):
    draw = ImageDraw.Draw(img)
    draw.text(xy, text, font=font(size), fill=(20, 20, 20), stroke_width=2, stroke_fill=BG)
    return img


def grid(tiles, cols, pad=4):
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w + (cols - 1) * pad, rows * h + (rows - 1) * pad), (180, 180, 180))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols) * (w + pad), (i // cols) * (h + pad)))
    return sheet


def path_image(seg_joints, frames, root_orient=None, size=420):
    """Top-down pelvis path in the actor's initial frame: forward is up."""
    heads = facing(seg_joints, root_orient)
    fwd0 = heads[0]
    left0 = np.cross([0, 0, 1], fwd0)
    rel = seg_joints[:, PELVIS] - seg_joints[0, PELVIS]
    xy = np.stack([-(rel @ left0), rel @ fwd0], 1)            # x = actor's right, y = forward
    hxy = np.stack([-(heads @ left0), heads @ fwd0], 1)
    span = max(1.0, np.abs(xy).max() * 2.4)
    scale = size / span

    def px(p):
        return (size / 2 + p[0] * scale, size / 2 - p[1] * scale)

    img = Image.new("RGB", (size, size), BG)
    draw = ImageDraw.Draw(img)
    step = 0.5 if span < 6 else 1.0
    for g in np.arange(-span, span + step, step):
        draw.line([px((g, -span)), px((g, span))], fill=(225, 225, 230))
        draw.line([px((-span, g)), px((span, g))], fill=(225, 225, 230))
    draw.line([px(p) for p in xy], fill=(90, 90, 90), width=2)
    for k, f in enumerate(frames):
        x, y = px(xy[f])
        tip = px(xy[f] + hxy[f] * span * 0.06)
        draw.line([(x, y), tip], fill=(30, 140, 60), width=3)
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(30, 30, 30))
        draw.text((x + 6, y - 16), str(k), font=font(14), fill=(20, 20, 20))
    label(img, f"Top view of pelvis path. Up = initial facing. Grid {step:g} m. Green = facing.", 12)
    return img


class SegmentRenderer:
    def __init__(self, model_path, tile=(240, 320), hand_tile=150):
        self.tile = tile
        self.hand_tile = hand_tile
        self.model = smplx_motion.MeshModel(model_path)
        self.scene = Scene(self.model)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.scene.renderer.delete()

    def render(self, motion, start, end, frames):
        """Return three PIL images aligned to the absolute source frame indices."""
        geom = self.model.geometry_frames(motion, frames)
        verts = [geom[f][0] for f in frames]
        joints = [geom[f][1] for f in frames]
        seg_joints = motion["joints"][start:end]
        seg_root = motion["root_orient"][start:end]
        headings = facing(seg_joints, seg_root)[frames - start]
        times = (frames - start) / FPS
        self.scene.set_floor(seg_joints[:, PELVIS].mean(0), floor_height(motion["joints"]) - 0.06)
        return {
            "body.jpg": self.body_strip(verts, joints, headings, times, (end - start) / FPS),
            "hands.jpg": self.hands(verts, joints, times),
            "path.jpg": path_image(seg_joints, frames - start, seg_root),
        }

    def body_strip(self, verts, joints, headings, times, total):
        w, h = self.tile
        poses, half = follow_cameras(verts, joints, headings, aspect=w / h)
        self.scene.show_floor(True)
        tiles = [label(Image.fromarray(self.scene.render(v, p, half, self.tile)), f"Image {k}  t={t:.1f}s")
                 for k, (v, p, t) in enumerate(zip(verts, poses, times))]
        sheet = grid(tiles, 4 if len(tiles) <= 8 else (len(tiles) + 1) // 2)
        return self.caption_bar(
            sheet,
            f"Body, {total:.1f} s clip, each tile's camera follows the pelvis and is turned to view the actor "
            "from the front-right at that moment, so turning is not visible here (see path image and heading); "
            "floor grid is fixed to the world (0.5 m). Blue = LEFT hand, red = RIGHT hand.",
        )

    def hands(self, verts, joints, times):
        s = self.hand_tile
        tiles = []
        self.scene.show_floor(False)
        for side in ("left", "right"):
            ids = np.unique(self.scene.hand_faces[side])
            for k, (v, j) in enumerate(zip(verts, joints)):
                pose = hand_camera(j, v[ids], side)
                img = Image.fromarray(self.scene.render(v, pose, 0.11, (s, s), faces=self.scene.hand_faces[side]))
                tiles.append(label(img, f"{side[0].upper()} {k}", 12))
        self.scene.show_floor(True)
        sheet = grid(tiles, len(verts))
        return self.caption_bar(sheet, "Hands seen from the palm side, fingers up. Top row LEFT (blue), "
                                       "bottom row RIGHT (red). Columns = images 0-%d." % (len(verts) - 1))

    @staticmethod
    def caption_bar(img, text, size=13):
        """Put `text` above the image, wrapped to its width."""
        f = font(size)
        lines, line = [], ""
        for word in text.split():
            trial = f"{line} {word}".strip()
            if f.getlength(trial) > img.width - 12 and line:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
        bar_h = 6 + 18 * len(lines)
        out = Image.new("RGB", (img.width, img.height + bar_h), BG)
        for i, text_line in enumerate(lines):
            label(out, text_line, size, (6, 3 + 18 * i))
        out.paste(img, (0, bar_h))
        return out
