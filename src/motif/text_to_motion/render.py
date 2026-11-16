"""Render generated MOTIF and HumanML3D motions side by side as SMPL-X meshes."""

import argparse
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .viewer import DEFAULT_CACHE, DEFAULT_MODEL, discover_runs, load_comparison


WIDTH, PANEL_W, PANEL_H, FPS = 1024, 482, 468, 24
PANEL_POSITIONS = ((20, 64), (522, 64))
LABELS = ("HumanML3D", "MOTIF")
COLORS = ("#364152", "#116b72")
Y_UP_TO_Z_UP = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float32)


def skin_motion(rig, animation):
    """Apply the same rest vertices and four bone influences as the viewer."""
    from scipy.spatial.transform import Rotation

    quats = animation.wxyzs[..., [1, 2, 3, 0]]
    rotations = Rotation.from_quat(quats.reshape(-1, 4)).as_matrix().astype(np.float32)
    rotations = rotations.reshape(*quats.shape[:2], 3, 3)
    offset = animation.positions - (rotations @ rig.joints[..., None])[..., 0]
    transforms = np.concatenate((rotations, offset[..., None]), axis=-1)
    rest = np.column_stack((rig.vertices, np.ones(len(rig.vertices), dtype=np.float32)))
    vertices = np.empty((len(rotations), len(rest), 3), dtype=np.float32)
    for start in range(0, len(rotations), 8):
        frames = slice(start, start + 8)
        blend = rig.weights @ transforms[frames].reshape(-1, len(rig.joints), 12)
        vertices[frames] = np.einsum("fvij,vj->fvi", blend.reshape(*blend.shape[:2], 3, 4), rest)
    vertices[..., 1] -= animation.floor
    return vertices @ Y_UP_TO_Z_UP.T


def camera_tracks(vertices, animations, fps):
    from scipy.ndimage import gaussian_filter1d

    azimuth, elevation = np.radians([35, 12])
    forward = np.array([np.cos(elevation) * np.sin(azimuth),
                        np.cos(elevation) * np.cos(azimuth), np.sin(elevation)])
    right = np.cross((0, 0, 1), forward)
    right /= np.linalg.norm(right)
    rotation = np.column_stack((right, np.cross(forward, right), forward))
    height = max(1.7, max(float(mesh[..., 2].max()) for mesh in vertices)) / 2
    centers = [
        gaussian_filter1d(animation.positions[:, 0] @ Y_UP_TO_Z_UP.T, fps / 2, axis=0, mode="nearest")
        for animation in animations
    ]
    half_height = 1.1
    for mesh, center in zip(vertices, centers):
        center[:, 2] = height
        points = (mesh - center[:, None]) @ rotation[:, :2]
        half_height = max(half_height, 1.1 * float(np.abs(points[..., 1]).max()),
                          1.1 * float(np.abs(points[..., 0]).max()) * PANEL_H / PANEL_W)
    return rotation, centers, half_height


class MeshRenderer:
    def __init__(self, rig, rotation, centers, half_height):
        import pyrender
        import trimesh

        self.pyrender = pyrender
        self.trimesh = trimesh
        self.rig = rig
        self.rotation = rotation
        self.scene = pyrender.Scene(bg_color=[0.97, 0.97, 0.98, 1], ambient_light=[0.45] * 3)
        self.camera = self.scene.add(pyrender.OrthographicCamera(
            xmag=half_height * PANEL_W / PANEL_H, ymag=half_height, znear=0.01, zfar=100,
        ))
        self.light = self.scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=2.5))
        self.colors = np.tile([192, 197, 207, 255], (len(rig.vertices), 1)).astype(np.uint8)
        for bones, color in (([20, *range(25, 40)], [86, 138, 220]),
                             ([21, *range(40, 55)], [210, 99, 90])):
            self.colors[rig.weights[:, bones].sum(axis=1) > 0.3, :3] = color
        self.add_floor(np.concatenate(centers)[:, :2])
        self.renderer = pyrender.OffscreenRenderer(PANEL_W, PANEL_H)

    def add_floor(self, path):
        center = np.round(path.mean(axis=0))
        radius = max(6, int(np.ceil(np.abs(path - center).max())) + 3)
        grid = []
        for step in np.arange(-radius, radius + 0.5, 0.5):
            for size, offset in (((2 * radius, 0.006, 0.002), (0, step)),
                                 ((0.006, 2 * radius, 0.002), (step, 0))):
                line = self.trimesh.creation.box(size)
                line.visual.face_colors = [215, 215, 220, 255]
                line.apply_translation([*(center + offset), -0.002])
                grid.append(line)
        self.scene.add(self.pyrender.Mesh.from_trimesh(self.trimesh.util.concatenate(grid), smooth=False))

    def frame(self, vertices, center):
        mesh = self.trimesh.Trimesh(vertices, self.rig.faces, process=False)
        mesh.visual.vertex_colors = self.colors
        node = self.scene.add(self.pyrender.Mesh.from_trimesh(mesh, smooth=True))
        pose = np.eye(4)
        pose[:3, :3] = self.rotation
        pose[:3, 3] = center + 10 * self.rotation[:, 2]
        self.scene.set_pose(self.camera, pose)
        self.scene.set_pose(self.light, pose)
        try:
            return self.renderer.render(self.scene)[0]
        finally:
            self.scene.remove_node(node)


def comparison_background(prompt):
    from PIL import Image, ImageDraw, ImageFont

    def font(size, bold=False):
        face = "Lato-Bold.ttf" if bold else "Lato-Regular.ttf"
        try:
            return ImageFont.truetype(face, size)
        except OSError:
            return ImageFont.load_default(size)

    caption_font = font(24)
    lines = []
    for paragraph in prompt.splitlines() or [""]:
        line = ""
        for word in paragraph.split():
            candidate = f"{line} {word}".strip()
            if line and caption_font.getlength(candidate) > WIDTH - 40:
                lines.append(line)
                candidate = word
            line = candidate
        lines.append(line)
    image = Image.new("RGB", (WIDTH, 628 + 28 * (len(lines) - 1)), "#f6f8fa")
    draw = ImageDraw.Draw(image)
    for (x, y), name, color in zip(PANEL_POSITIONS, LABELS, COLORS):
        draw.rounded_rectangle((x - 1, 17, x + PANEL_W, y + PANEL_H + 1), radius=12,
                               fill="white", outline="#d5dce3", width=2)
        draw.rounded_rectangle((x + 20, 40, x + 32, 52), radius=3, fill=color)
        draw.text((x + 42, 45), f"Trained on {name}", font=font(22, bold=True), fill=color, anchor="lm")
    draw.text((20, 555), "Input caption", font=font(16, bold=True), fill="#415166")
    for index, line in enumerate(lines):
        draw.text((20, 578 + 28 * index), line, font=caption_font, fill="#17212c")
    return image


def write_video(path, background, rig, animations, fps):
    from PIL import Image

    vertices = [skin_motion(rig, animation) for animation in animations]
    rotation, centers, half_height = camera_tracks(vertices, animations, fps)
    renderer = MeshRenderer(rig, rotation, centers, half_height)
    frame_count = math.ceil((max(len(mesh) for mesh in vertices) / fps + 0.45) * FPS)
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{background.width}x{background.height}", "-r", str(FPS), "-i", "-",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
               "-movflags", "+faststart", str(path)]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for frame in range(frame_count):
                sample = frame * fps / FPS
                image = background.copy()
                for mesh, center, position in zip(vertices, centers, PANEL_POSITIONS):
                    start = min(int(sample), len(mesh) - 1)
                    end = min(start + 1, len(mesh) - 1)
                    weight = sample - int(sample)
                    vertex = mesh[start] + weight * (mesh[end] - mesh[start])
                    camera = center[start] + weight * (center[end] - center[start])
                    image.paste(Image.fromarray(renderer.frame(vertex, camera)), position)
                encoder.stdin.write(image.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("ffmpeg could not encode the comparison video")
    finally:
        renderer.renderer.delete()


def write_gif(video, preview):
    filters = ("fps=10,scale=640:-1:flags=lanczos,split[a][b];"
               "[a]palettegen=max_colors=64:stats_mode=diff[p];"
               "[b][p]paletteuse=dither=none:diff_mode=rectangle")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(video),
                    "-filter_complex_threads", "2", "-filter_complex", filters,
                    "-loop", "0", str(preview)], check=True)


def render_run(inputs, out, args):
    from .smplx_fit import load_animations

    video = out / "comparison.mp4"
    preview = out / "comparison.gif"
    existing = video.is_file() and not args.overwrite
    if existing and (not args.gif or preview.is_file()):
        print(f"Skipping existing {video}", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".motif-render-", dir=out) as directory:
        temp = Path(directory)
        new_video = temp / video.name
        new_preview = temp / preview.name
        if not existing:
            fps, prompt, motions = load_comparison(inputs)
            by_model = dict(motions)
            if set(by_model) != set(LABELS):
                raise ValueError("need one HumanML3D and one MOTIF motion for the same caption")
            rig, animations = load_animations(
                [(name, by_model[name]) for name in LABELS], args.smplx_model, args.fit_device, args.cache_dir,
            )
            write_video(new_video, comparison_background(prompt), rig, animations, fps)
        if args.gif or preview.is_file():
            write_gif(video if existing else new_video, new_preview)
            new_preview.replace(preview)
        if not existing:
            new_video.replace(video)
    print(video, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="A generation folder, a parent of generation folders, or a combined NPZ")
    parser.add_argument("--out", type=Path, default=Path("outputs/renders"), help="Parent directory for rendered comparisons")
    parser.add_argument("--smplx-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--fit-device", default="cpu", help="SMPL-X fitting device, such as cpu or cuda")
    parser.add_argument("--gif", action="store_true", help="Also write a looping GIF for README previews")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing renders")
    args = parser.parse_args()

    if not args.input.exists():
        parser.error(f"Input does not exist: {args.input}")
    if not args.smplx_model.is_file():
        parser.error(f"SMPL-X model not found at {args.smplx_model}. Pass --smplx-model or see the README.")
    if not shutil.which("ffmpeg"):
        parser.error("ffmpeg is required to save rendered comparisons.")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    runs = discover_runs([args.input]) or {args.input.stem if args.input.is_file() else args.input.resolve().name: [args.input]}
    if len(runs) > 1:
        print(f"Rendering {len(runs)} comparisons", flush=True)
    for name, paths in runs.items():
        try:
            render_run(paths, args.out / name, args)
        except ModuleNotFoundError as error:
            if error.name not in {"pyrender", "trimesh", "PIL"}:
                raise
            parser.error("Install the render extra with uv run --extra render motif-render.")
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
            parser.exit(1, f"{name}: {error}\n")


if __name__ == "__main__":
    main()
