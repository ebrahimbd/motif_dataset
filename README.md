# MOTIF

MOTIF is an optical motion capture dataset for humanoid robotics. It combines
whole-body motion and detailed finger articulation with English captions and
motions retargeted to the Unitree G1. Its 7,620 clips span locomotion, dance,
object and scene interactions, acting, and everyday activities. Each of the
25,992 annotated segments has three English captions in short, detailed, and
plain versions.

This repository accompanies **MOTIF: A Language-Annotated Motion Capture Dataset
with Integrated Fingers**. [Project website](https://motifdataset.github.io/)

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
