"""Print one MOTIF motion segment and its captions."""

import argparse

from .dataset import SPLITS, MotifDataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="Directory containing the extracted motions.parquet")
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--motion-id", help="Five-character ID. Defaults to the split's first motion.")
    args = parser.parse_args()

    try:
        dataset = MotifDataset(args.data_root)
        segments = dataset.annotations(args.split, args.motion_id)
        if not segments:
            parser.error(f"No captioned segments in {args.split} for motion {args.motion_id or '(any)'}")
        segment = segments[0]
        motion_id = segment["motion_id"]
        motion = dataset.motion(motion_id)
        joints = dataset.load_smplx_joints(motion_id, segment=segment)
    except (FileNotFoundError, KeyError, ValueError) as error:
        parser.error(str(error))

    print(f"Motion {motion_id}, segment {segment['segment_id']}")
    if "start_frame" in segment:
        print(f"BVH frames [{segment['start_frame']}, {segment['end_frame']}) at {motion['bvh_fps']} Hz")
    else:
        print(f"SMPL-X frames [{segment['start']}, {segment['end']}) at {motion['smplx_fps']} Hz")
    print(f"SMPL-X joints: {joints.shape} at {motion['smplx_fps']} Hz")
    for caption in dataset.caption_texts(segment):
        print(caption)


if __name__ == "__main__":
    main()
