"""Generate the three MOTIF captions for selected motion segments."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq

from motif.dataset import MotifDataset, SPLITS
from . import api, validation


ASSETS = Path(__file__).resolve().parent
IMAGE_NAMES = ("body", "hands", "path")


def load_stage(stage):
    prompt = (ASSETS / "prompts" / f"{stage}.txt").read_text(encoding="utf-8")
    instructions, template = prompt.split("=== USER ===\n", 1)
    schema = json.loads((ASSETS / "schemas" / f"{stage}.json").read_text(encoding="utf-8"))
    return instructions.strip(), template, schema


def fill(template, **values):
    return re.sub(r"\{(\w+)\}", lambda match: values.get(match[1], match[0]), template)


def metadata_text(motion, start, end, supplied):
    take = supplied.get("take", "")
    props = ", ".join(supplied.get("props", []))
    fps = motion["smplx_fps"]
    duration = motion["smplx_frames"] / fps
    a, b = start / fps, end / fps
    fraction = (a + b) / (2 * duration)
    where = "start" if fraction < 0.33 else "middle" if fraction < 0.67 else "end"
    others = motion.get("co_captured")
    return "\n".join([
        f"take name: {take or 'not provided'}",
        f"props: {props or 'not provided'}",
        f"other people recorded at the same time: {len(others) if others is not None else 'not provided'}",
        f"position: this clip is {a:.1f}-{b:.1f} s of a {duration:.1f} s recording, near its {where}",
    ])


def checked_stage(client, model, stage, prompt, check, *, max_output_tokens, images=()):
    instructions, user_text, schema = prompt
    feedback = ""
    fallback = None
    for attempt in range(2):
        output = api.request(
            client, model=model, stage=stage, instructions=instructions,
            text=user_text + feedback, schema=schema, max_output_tokens=max_output_tokens, images=images,
        )
        try:
            errors, _ = check(output) if isinstance(output, dict) else (["incomplete structured output"], [])
        except (KeyError, TypeError, ValueError, IndexError, AttributeError):
            errors = ["invalid structured output"]
        hard, style = validation.split_errors(errors)
        if not hard:
            if not style or attempt == 1:
                return output
            fallback = output
        feedback = "\n\nYour previous answer was rejected: " + "; ".join(hard + style) + ". Answer again."
        if isinstance(output, dict):
            feedback += "\nYour previous answer was:\n" + json.dumps(output, ensure_ascii=False)
    if fallback is not None:
        return fallback
    raise api.CaptionAPIError(f"{stage} did not pass validation after two attempts.")


def atomic_write(path, write):
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_metadata(path):
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Take metadata must be a JSON object keyed by motion ID.")
    for entry in payload.values():
        if not isinstance(entry, dict) or entry.keys() - {"take", "props"}:
            raise ValueError("Take metadata entries accept only the take and props fields.")
        props = entry.get("props", [])
        if not isinstance(entry.get("take", ""), str) or not isinstance(props, list) or not all(
            isinstance(prop, str) for prop in props
        ):
            raise ValueError("Take names must be strings and props must be lists of strings.")
    return payload


def caption_segments(args, dataset, rows):
    from . import measurements
    from .render import SegmentRenderer
    from .smplx_motion import load

    user_metadata = load_metadata(args.take_metadata)
    stages = {name: load_stage(name) for name in ("observation", "captions")}
    config = {
        "model": args.model,
        "split": args.split,
        "segments": [row["segment_id"] for row in rows],
        "metadata_sha256": sha256(json.dumps(user_metadata, sort_keys=True).encode()).hexdigest(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.prepare_only:
        config_path = args.out / "caption-run.json"
        if config_path.exists():
            if json.loads(config_path.read_text(encoding="utf-8")) != config:
                raise ValueError("Use a fresh output directory when changing the split, model, segment selection or take metadata.")
        else:
            atomic_write(config_path, lambda path: path.write_text(json.dumps(config) + "\n", encoding="utf-8"))

    results = []
    api_client = nullcontext(None) if args.prepare_only else api.make_client()
    with api_client as client, SegmentRenderer(args.smplx_model) as renderer:
        for motion_id, segments in groupby(rows, key=lambda row: row["motion_id"]):
            motion = None
            info = dataset.motion(motion_id)
            supplied = user_metadata.get(motion_id, {})
            for segment in segments:
                sid = segment["segment_id"]
                if re.fullmatch(r"[0-9]{5}_[0-9]{5}_[0-9]{5}", sid) is None:
                    raise ValueError("Expected a MOTIF segment ID with five digits per field.")
                span = dataset.smplx_frame_slice(motion_id, segment)
                start, end = span.start, span.stop
                result_path = args.out / f"{sid}.json"
                if not args.prepare_only and result_path.is_file():
                    results.append(json.loads(result_path.read_text(encoding="utf-8")))
                    continue
                if motion is None:
                    motion = load(dataset.motion_path(motion_id, "smplx"), args.smplx_model)
                frames = measurements.image_frames(start, end)
                images = renderer.render(motion, start, end, frames)
                measurement_text = measurements.describe(motion, start, end, frames, model_path=args.smplx_model)
                if args.prepare_only:
                    folder = args.out / sid
                    folder.mkdir(exist_ok=True)
                    for name, image in images.items():
                        image.save(folder / name, quality=90)
                    (folder / "measurements.txt").write_text(measurement_text + "\n", encoding="utf-8")
                    print(sid, flush=True)
                    continue
                meta = metadata_text(info, start, end, supplied)
                instructions, template, schema = stages["observation"]
                observe_text = fill(template, metadata=meta, summary=measurement_text, n_images=str(len(frames)))
                try:
                    observation = checked_stage(
                        client, args.model, "observation", (instructions, observe_text, schema),
                        lambda output: validation.check_observation(output, len(frames)),
                        max_output_tokens=16000,
                        images=[(name, images[f"{name}.jpg"]) for name in IMAGE_NAMES],
                    )
                    instructions, template, schema = stages["captions"]
                    semantic_text = fill(template, metadata=meta, summary=measurement_text,
                                         observation=json.dumps(observation, ensure_ascii=False))
                    support = measurements.support_facts(motion, start, end, model_path=args.smplx_model)
                    captions = checked_stage(
                        client, args.model, "captions", (instructions, semantic_text, schema),
                        lambda output: validation.check_captions(
                            output, observation, supplied.get("take", ""), support,
                        ),
                        max_output_tokens=8000,
                    )
                except api.CaptionAPIError as error:
                    raise api.CaptionAPIError(f"{sid}: {error}") from None
                result = {
                    "segment_id": sid, "motion_id": motion_id, "start": start, "end": end,
                    "captions": [caption["text"] for caption in captions["captions"]],
                }
                atomic_write(result_path, lambda path: path.write_text(
                    json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8",
                ))
                results.append(result)
                print(sid, flush=True)
    if results:
        schema = pa.schema([
            ("segment_id", pa.string()), ("motion_id", pa.string()),
            ("start", pa.int32()), ("end", pa.int32()), ("captions", pa.list_(pa.string(), 3)),
        ])
        table = pa.Table.from_pylist(results, schema=schema)
        atomic_write(args.out / f"{args.split}.parquet", lambda path: pq.write_table(table, path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path, help="Extracted MOTIF dataset")
    parser.add_argument("--smplx-model", required=True, type=Path, help="Neutral SMPL-X model NPZ")
    parser.add_argument("--out", required=True, type=Path, help="Directory for results")
    parser.add_argument("--split", choices=SPLITS, default="test")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--segment-id", action="append", help="Segment ID; may be repeated")
    selection.add_argument("--limit", type=int, help="Use the first N segments in the chosen split")
    selection.add_argument("--all", action="store_true", help="Process the entire chosen split")
    parser.add_argument("--prepare-only", action="store_true", help="Render and measure locally without API calls")
    parser.add_argument("--model", help="Model with Responses API image and structured-output support")
    parser.add_argument("--take-metadata", type=Path, help="Optional JSON mapping motion IDs to take and props")
    args = parser.parse_args()
    if not args.prepare_only and not args.model:
        parser.error("--model is required for caption generation")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        root = args.data_root.resolve()
        if args.out.resolve().is_relative_to(root):
            raise ValueError("Choose an output directory outside the extracted MOTIF dataset.")
        dataset = MotifDataset(root)
        rows = dataset.annotations(args.split)
        if args.segment_id:
            selected = set(args.segment_id)
            rows = [row for row in rows if row["segment_id"] in selected]
            if len(rows) != len(selected):
                raise ValueError("One or more requested segments are missing from the chosen split.")
        elif args.limit is not None:
            rows = rows[:args.limit]
        if not rows:
            raise ValueError("No segments selected.")
        rows.sort(key=lambda row: (row["motion_id"], row["segment_id"]))
        caption_segments(args, dataset, rows)
    except (api.CaptionAPIError, ValueError, OSError, ImportError) as error:
        parser.exit(1, f"motif-caption: {error}\n")


if __name__ == "__main__":
    main()
