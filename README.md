# MOTIF

Code for the paper **MOTIF: A Language-Annotated Motion Capture Dataset with
Integrated Fingers**. MOTIF pairs optical motion capture with English captions
for 25,992 motion segments.

## Dataset files

Get the ZIP bundles you need from the [MOTIF download page](https://motifdataset.github.io/snu-aril-motif-download/).
Extract them into the same parent directory. Each ZIP contains a `MOTIF/`
directory, so extracting into `data/` produces this layout:

| ZIP bundle | Path after extraction |
| --- | --- |
| `motif_metadata.zip` | `data/MOTIF/motions.parquet` |
| `motif_captions.zip` | `data/MOTIF/captions/` |
| `motif_bvh.zip` | `data/MOTIF/bvh/` |
| `motif_smplx.zip` | `data/MOTIF/smplx/` |
| `motif_retarget.zip` | `data/MOTIF/retarget/` |

Pass `data/MOTIF` as the dataset root if you use this layout. With the metadata,
captions, and SMPL-X bundles extracted, inspect a captioned motion using
[uv](https://docs.astral.sh/uv/):

```sh
uv run motif-inspect --data-root data/MOTIF --split test --motion-id 00021
```

## Paper code

1. [BVH to SMPL-X](pipelines/bvh_to_smplx/)
2. [SMPL-X to robot retargeting](pipelines/retarget/)
3. [Caption generation](docs/captioning.md)
4. [Text-to-motion training](docs/text_to_motion.md)
5. [Motion tracker training](pipelines/tracking/)

## Text-to-motion demo

![SMPL-X comparison with HumanML3D on the left and MOTIF on the right](examples/turning_kick/comparison.gif)

[Watch the MP4](examples/turning_kick/comparison.mp4) ·
[View the two NPZs and prompt](examples/turning_kick/)

Both GPTs use the same prompt, seed, and VQ-VAE. They generate 22 body joints at
20 Hz. Hands and face stay neutral in the preview.

To view the bundled example interactively, put the
[neutral SMPL-X model](https://smpl-x.is.tue.mpg.de/) at
`models/smplx/SMPLX_NEUTRAL.npz`. Run the viewer from the repository root
and open the URL it prints:

```sh
uv run motif-view examples/turning_kick
```

With FFmpeg and OpenGL available, render the bundled motion to an MP4 and GIF:

```sh
uv run --extra render motif-render examples/turning_kick --gif
```

The text-to-motion implementation incorporates
[T2M-GPT](https://github.com/humanoidintelligence/t2m-gpt-smplx/tree/b8cdcf5d9c1b8ec2af6943a4592630dc35d60250)
and [HumanML3D](https://github.com/EricGuo5513/HumanML3D/tree/9176e8fb446b71c7d2a725eb5cf6fec1ae3b3c23)
code. The [upstream licenses](src/motif/text_to_motion/_vendor/) are included.
