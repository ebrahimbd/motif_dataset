# MOTIF

MOTIF (Motion Including Fingers) pairs optical motion capture with English
captions for 25,992 motion segments. The [Hugging Face dataset](https://huggingface.co/datasets/kyung-rok/motif_dataset_hf)
is private while the release is in preparation.

![SMPL-X comparison with HumanML3D on the left, MOTIF on the right, and the shared input caption below](examples/turning_kick/comparison.gif)

[Watch the MP4](examples/turning_kick/comparison.mp4) ·
[View the two NPZs and prompt](examples/turning_kick/)

Both GPTs use the same prompt, seed, and VQ-VAE. The baseline generates
22 body joints at 20 Hz. Hands and face stay neutral in the preview.

## Try it

Run these commands from the repository root with [uv](https://docs.astral.sh/uv/).
To view the bundled example, put the [neutral SMPL-X model](https://smpl-x.is.tue.mpg.de/)
at `models/smplx/SMPLX_NEUTRAL.npz`, then open the URL printed by:

```sh
uv run motif-view examples/turning_kick
```

To generate the comparison again, use a local copy of the dataset with
the checkpoints in `../motif_dataset_hf/weights/`:

```sh
uv run --extra t2m motif-generate --data-root ../motif_dataset_hf \
  --text "$(cat examples/turning_kick/prompt.txt)" --model both \
  --seed 340545875 --device cpu --out outputs/turning_kick
```

## Render or inspect

```sh
uv run --extra render motif-render outputs
uv run motif-inspect --data-root ../motif_dataset_hf --split test --motion-id 00021
```

The renderer uses FFmpeg and OpenGL (EGL on headless Linux) and writes an
MP4 per run under `outputs/renders/`. Pass a single run folder to render
just that run, or add `--gif` for an animated preview.

The baseline uses [T2M-GPT](https://github.com/humanoidintelligence/t2m-gpt-smplx/tree/b8cdcf5d9c1b8ec2af6943a4592630dc35d60250)
and [HumanML3D](https://github.com/EricGuo5513/HumanML3D/tree/9176e8fb446b71c7d2a725eb5cf6fec1ae3b3c23) code.
[Upstream licenses](src/motif/text_to_motion/_vendor/) are included with the source.
