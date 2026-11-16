"""Fit and play SMPL-X bodies from generated NPZ motion files in Viser."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic, sleep

import numpy as np


DEFAULT_MODEL = Path("models/smplx/SMPLX_NEUTRAL.npz")
DEFAULT_CACHE = Path(".cache/motif/smplx")
LABELS = {"motif": "MOTIF", "humanml3d": "HumanML3D"}
COLORS = {"MOTIF": (86, 140, 211), "HumanML3D": (218, 150, 99)}


def load_motion(path):
    with np.load(path, allow_pickle=False) as clip:
        fps, text = float(clip["fps"]), str(clip["text"])
        if fps <= 0 or not np.isfinite(fps) or str(clip["up_axis"]) != "y":
            raise ValueError("Expected a finite frame rate and Y-up joints")
        motions = [(LABELS[name], clip[f"joints_{name}"]) for name in map(str, clip["models"])]
    if not motions or any(j.ndim != 3 or j.shape[1:] != (22, 3) or len(j) == 0
                          or not np.isfinite(j).all() for _, j in motions):
        raise ValueError("Expected non-empty (frames, 22, 3) joint arrays")
    return fps, text, motions


def load_comparison(paths):
    files = [file for path in paths
             for file in (sorted(path.glob("*.npz")) if path.is_dir() else [path])]
    if not files:
        raise ValueError("No NPZ files found")
    fps, text, motions = load_motion(files[0])
    for path in files[1:]:
        other_fps, other_text, other_motions = load_motion(path)
        if fps != other_fps or text != other_text:
            raise ValueError(f"{path} has a different frame rate or prompt")
        motions.extend(other_motions)
    if len({name for name, _ in motions}) != len(motions):
        raise ValueError("Choose one NPZ per model or a single combined NPZ")
    order = list(LABELS.values())
    motions.sort(key=lambda motion: order.index(motion[0]))
    return fps, text, motions


def discover_runs(inputs):
    if len(inputs) != 1 or not inputs[0].is_dir():
        return {}
    root = inputs[0]
    if any(root.glob("*.npz")):
        return {}
    return {
        child.name: [child]
        for child in sorted(root.iterdir())
        if not child.name.startswith(".") and child.is_dir() and any(child.glob("*.npz"))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path,
                        help="An outputs directory, a run directory, or one or more .npz files")
    parser.add_argument("--smplx-model", type=Path, default=DEFAULT_MODEL, help=f"Neutral SMPL-X NPZ (default: {DEFAULT_MODEL})")
    parser.add_argument("--fit-device", default="cpu", help="Device used to fit SMPL-X (default: cpu)")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8080, type=int)
    args = parser.parse_args()
    model = args.smplx_model.expanduser()
    if not model.is_file():
        parser.error(
            f"SMPL-X model not found at {model}. See the README for the official download, "
            "or pass --smplx-model /path/to/SMPLX_NEUTRAL.npz."
        )
    try:
        from .smplx_fit import load_animations
    except ModuleNotFoundError as error:
        if error.name not in {"torch", "smplx", "scipy"}:
            raise
        parser.error("Install the default viewer dependencies with uv sync.")

    import viser

    cache = args.cache_dir.expanduser()

    def load_run(paths):
        fps, text, motions = load_comparison(paths)
        rig, clips = load_animations(motions, model, args.fit_device, cache)
        return fps, text, rig, clips

    try:
        runs = discover_runs(args.inputs)
        current_run = next(iter(runs), None)
        fps, text, rig, animations = load_run(runs.get(current_run, args.inputs))
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    server = viser.ViserServer(host=args.host, port=args.port, verbose=False)
    server.scene.set_up_direction("+y")
    server.scene.add_grid("/floor", width=12, height=12, plane="xz")
    run = server.gui.add_dropdown("Run", tuple(runs), initial_value=current_run) if len(runs) > 1 else None
    prompt = server.gui.add_text("Prompt", initial_value=text, disabled=True)

    def frame_counts():
        return " · ".join(f"{clip.name} ({len(clip.positions)} frames)" for clip in animations)

    def model_options():
        names = tuple(clip.name for clip in animations)
        return ("Both", *names) if len(names) > 1 else names

    summary = server.gui.add_markdown(frame_counts())
    options = model_options()
    selection = None
    if run is not None or len(options) > 1:
        selection = server.gui.add_dropdown("Model", options, disabled=len(options) == 1)
    playing = server.gui.add_checkbox("Play", initial_value=True)
    speed = server.gui.add_slider("Speed (×)", min=0.25, max=2.0, step=0.25, initial_value=1.0)
    frame = server.gui.add_slider("Frame", min=0, max=max(len(a.positions) for a in animations) - 1,
                                 step=1, initial_value=0)

    handles = {}

    def add_missing_meshes():
        rest_quaternions = np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (len(rig.joints), 1))
        for animation in animations:
            name = animation.name
            if name in handles:
                continue
            node = f"/motion/{name}"
            label = server.scene.add_label(f"{node}/label", text=name)
            mesh = server.scene.add_mesh_skinned(
                f"{node}/mesh", vertices=rig.vertices, faces=rig.faces,
                bone_wxyzs=rest_quaternions, bone_positions=rig.joints, skin_weights=rig.weights,
                color=COLORS[name], cast_shadow=False, receive_shadow=False,
            )
            handles[name] = mesh, label

    def layout(model_name):
        active = []
        x = 0.0
        gap = 1.0
        shown = [clip for clip in animations if model_name in ("Both", clip.name)]
        visible_names = {clip.name for clip in shown}
        for name, (mesh, label) in handles.items():
            mesh.visible = label.visible = name in visible_names
        for animation in shown:
            mesh, label = handles[animation.name]
            lo, hi = animation.bounds_min, animation.bounds_max
            width = float(hi[0] - lo[0])
            mesh.position = (x - float(lo[0]), -animation.floor, 0.0)
            label.position = (x + width / 2, float(hi[1]) - animation.floor + 0.2, float(hi[2]))
            x += width + gap
            active.append((animation, mesh, label))
        z_min = min(float(a.bounds_min[2]) for a, _, _ in active)
        z_max = max(float(a.bounds_max[2]) for a, _, _ in active)
        frame.max = max(len(a.positions) for a, _, _ in active) - 1
        if frame.value > frame.max:
            frame.value = frame.max
        return active, (x - gap, z_min, z_max)

    def draw(active, index):
        for animation, mesh, _ in active:
            step = min(index, len(animation.positions) - 1)
            # Bone handles update the browser's existing skin without rebuilding its geometry.
            for bone, rotation, position in zip(mesh.bones, animation.wxyzs[step], animation.positions[step]):
                bone.wxyz = rotation
                bone.position = position

    selected = options[0]
    with server.atomic():
        add_missing_meshes()
        active, bounds = layout(selected)
        draw(active, 0)

    @server.on_client_connect
    def place_camera(client):
        width, z_min, z_max = bounds
        center = width / 2
        depth = (z_max + z_min) / 2
        fov = float(np.deg2rad(38))
        fit_width = width / (2 * np.tan(fov / 2) * max(client.camera.aspect, 0.1))
        framing = max(3.6, 1.3 * max(width, z_max - z_min), 1.1 * fit_width + (z_max - z_min) / 2)
        client.camera.fov = fov
        client.camera.position = (center + 0.15 * framing, 1.8, depth + framing)
        client.camera.look_at = (center, 1.0, depth)

    print(f"Open http://{args.host}:{server.get_port()} to view the generated motion", flush=True)
    last_tick = monotonic()
    last_frame = 0
    remainder = 0.0
    loader = ThreadPoolExecutor(max_workers=1)
    pending = None
    try:
        while True:
            sleep(min(0.01, 1 / fps))
            now = monotonic()
            dt = now - last_tick
            last_tick = now
            if pending is not None:
                if not pending.done():
                    continue
                completed, pending = pending, None
                if loading_run == run.value:
                    try:
                        fps, text, _, animations = completed.result()
                    except (OSError, KeyError, ValueError, RuntimeError) as error:
                        run.value = current_run
                        summary.content = f"Could not load {loading_run}."
                        print(f"Could not load {loading_run}: {error}", flush=True)
                    else:
                        current_run = loading_run
                        with server.atomic():
                            prompt.value = text
                            summary.content = frame_counts()
                            selection.options = model_options()
                            selection.disabled = len(selection.options) == 1
                            selected = selection.value
                            add_missing_meshes()
                            frame.value = 0
                            active, bounds = layout(selected)
                            draw(active, 0)
                            for client in server.get_clients().values():
                                place_camera(client)
                        last_frame = 0
                        remainder = 0.0
                        continue
                else:
                    summary.content = frame_counts()
            if run is not None and (requested := run.value) != current_run:
                loading_run = requested
                summary.content = f"Loading {loading_run}…"
                pending = loader.submit(load_run, runs[loading_run])
                continue

            model_name = selection.value if selection is not None else selected
            if model_name != selected:
                with server.atomic():
                    active, bounds = layout(model_name)
                    last_frame = int(frame.value)
                    draw(active, last_frame)
                    for client in server.get_clients().values():
                        place_camera(client)
                selected = model_name

            if playing.value and server.get_clients():
                remainder += dt * fps * float(speed.value)
                elapsed_frames = int(remainder)
                remainder -= elapsed_frames
            else:
                elapsed_frames = 0
                remainder = 0.0
            index = (int(frame.value) + elapsed_frames) % (frame.max + 1)
            if index != last_frame or frame.value != index:
                with server.atomic():
                    if frame.value != index:
                        frame.value = index
                    if index != last_frame:
                        draw(active, index)
                last_frame = index
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        loader.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
