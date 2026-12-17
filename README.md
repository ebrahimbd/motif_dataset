# MOTIF

MOTIF is an optical motion capture dataset for humanoid robotics. It combines
whole-body motion and detailed finger articulation with English captions and
motions retargeted to the Unitree G1. Its 7,620 clips span locomotion, dance,
object and scene interactions, acting, and everyday activities. Each of the
25,992 annotated segments has three English captions in short, detailed, and
plain versions.

This repository accompanies **MOTIF: A Language-Annotated Motion Capture Dataset
with Integrated Fingers**. [Project website](https://motifdataset.github.io/)

## Environment setup

Install Python 3.10 or newer and [uv](https://docs.astral.sh/uv/). Clone the
repository and install the base environment for inspecting the dataset and
running the interactive viewer.

```sh
git clone https://github.com/kyungrokrho/motif_dataset.git
cd motif_dataset
uv sync --locked
```

Install optional dependencies for the workflows you use.

| Workflow | Setup |
| --- | --- |
| Caption generation | `uv sync --locked --extra captioning` |
| Text-to-motion training and generation | `uv sync --locked --extra t2m` |
| Offline video rendering | `uv sync --locked --extra render` |

For the viewer, caption rendering, or video rendering, download the neutral
model from [SMPL-X](https://smpl-x.is.tue.mpg.de/) and place the file at
`models/smplx/SMPLX_NEUTRAL.npz`. Offline rendering uses OpenGL (EGL on
headless Linux), and video export requires FFmpeg on your `PATH`.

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
captions, and SMPL-X bundles extracted, inspect a captioned motion.

```sh
uv run motif-inspect --data-root data/MOTIF --split test --motion-id 00021
```

## Paper code

1. **BVH to SMPL-X.** Convert captured skeleton motion to SMPL-X. [Reserved folder](pipelines/bvh_to_smplx/)
2. **Robot retargeting.** Transfer SMPL-X motion to the Unitree G1. [Reserved folder](pipelines/retarget/)
3. **Caption generation.** Generate short, detailed, and plain captions from motion renders. [Captioning guide](docs/captioning.md)
4. **Text-to-motion training.** Prepare training features, train the models, and generate motion from text. [Training guide](docs/text_to_motion.md)
5. **Motion tracker training.** Train a humanoid policy to follow reference motions. [Reserved folder](pipelines/tracking/)
