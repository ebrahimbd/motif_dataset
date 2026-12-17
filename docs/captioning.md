# Caption generation

Extract the metadata, captions, and SMPL-X ZIPs into the same directory as
described in the [README](../README.md#dataset-files). Use the neutral SMPL-X NPZ
from [SMPL-X](https://smpl-x.is.tue.mpg.de/). On headless Linux the renderer uses
EGL. The chosen split's captions Parquet supplies the segment IDs and 30 Hz
frame ranges. The existing caption text is unused during generation.

Start by rendering and measuring one segment locally.

```sh
uv run --extra captioning motif-caption \
  --data-root data/MOTIF --smplx-model models/smplx/SMPLX_NEUTRAL.npz \
  --split test --limit 1 --prepare-only --out outputs/caption-preview
```

The command saves the body strip, hand close-ups, pelvis path, and motion
measurements for each selected segment. To generate captions, set
`OPENAI_API_KEY` in your environment and choose a Responses API model that
supports image inputs, structured outputs, and reasoning effort. Set
`CAPTION_MODEL` to the model you want to use.

```sh
uv run --extra captioning motif-caption \
  --data-root data/MOTIF --smplx-model models/smplx/SMPLX_NEUTRAL.npz \
  --split test --limit 1 --model "$CAPTION_MODEL" --out outputs/captions
```

Use `--segment-id` to select a specific segment. Repeat it to select more than
one. Use `--all` to process the selected split. Each completed segment is saved
as JSON, and a completed run writes `<split>.parquet` with the same columns as
the released captions table. Rerun the same command against the same inputs
and output directory to skip saved segments. Use a fresh output directory if
the source motions, SMPL-X model, or take metadata change.

The observation stage sends the three images, measurements, and optional take
metadata to the API. The caption stage receives the observations and
measurements as text and writes the short, detailed, and plain captions. The
repository includes the prompts, response schemas, and validation rules used
for these stages. For take metadata you choose to send, pass
`--take-metadata path/to/metadata.json`. The JSON maps each motion ID to an
object with an optional `take` string and `props` list of strings. The command
uses only those fields from the metadata file. Published ZIPs supply segment
boundaries and the per-motion timing, while take names and props are optional
separate inputs.
