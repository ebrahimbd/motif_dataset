# MOTIF — Text-to-Motion Baseline and Dataset Tools

MOTIF (Motion Including Fingers) pairs optical motion capture with English
captions for 25,992 motion segments. This repository contains a T2M-GPT
baseline, a dataset loader, and tools to generate and view motions. The
[Hugging Face dataset repository](https://huggingface.co/datasets/kyung-rok/motif_dataset_hf)
is private while the dataset release is being prepared. The bundled
comparison and generated joint arrays can be viewed from this repository.

## Compare generations on a MOTIF test prompt

![Side-by-side SMPL-X animation with the HumanML3D-trained GPT at left, the MOTIF-trained GPT at right, and their input caption at the bottom](examples/turning_kick/comparison.gif)

[Watch the MP4](examples/turning_kick/comparison.mp4) ·
[Get the two generated motions and prompt](examples/turning_kick/)

MOTIF test segment `05817_00090_00368`, seed `340545875`.
Both GPTs receive the same caption, shown at the bottom of the video, and
use CLIP ViT-B/32 and the same VQ-VAE trained on MOTIF and HumanML3D.
The animation shows SMPL-X meshes fitted to the 22 body joints each model
generates at 20 Hz. Hands and face use fixed neutral poses. Finger motion
is available in the captured dataset.

## Generate motions

Run the commands from the repository root with [uv](https://docs.astral.sh/uv/).
Once the dataset weights are available to your account, set
`MOTIF_DATASET_REVISION` to the dataset commit or release tag.

```sh
uv run --extra t2m motif-generate \
  --dataset-repo kyung-rok/motif_dataset_hf \
  --revision "${MOTIF_DATASET_REVISION:?Set the dataset commit or tag}" \
  --model both --text "$(cat examples/turning_kick/prompt.txt)" \
  --seed 340545875 --device cpu --out outputs/turning_kick
```

For a local dataset copy, replace `--dataset-repo` and `--revision` with
`--data-root ../motif_dataset_hf`. The Hub path fetches only the weights needed
for the selected model. CLIP weights are cached on first use, or can be read
from a local directory specified by `--clip-cache`.

The output directory contains `gpt_vqmix_motif.npz`,
`gpt_vqmix_humanml3d.npz`, and `prompt.txt`. Each NPZ contains the prompt,
model label, frame rate, seed, and Y-up joint positions of shape
`(frames, 22, 3)`. Pass `--model motif` or `--model humanml3d` to generate
with one GPT.

## View in SMPL-X

Download the neutral NPZ from the [official SMPL-X site](https://smpl-x.is.tue.mpg.de/)
after accepting its [model terms](https://smpl-x.is.tue.mpg.de/modellicense.html).
Place it at `models/smplx/SMPLX_NEUTRAL.npz` or pass its location with
`--smplx-model`.

```sh
uv run motif-view examples/turning_kick
```

Open the URL printed by the viewer. For a remote server, forward port 8080
with `ssh -L 8080:127.0.0.1:8080 user@server`. The viewer fits the mesh to the
generated body joints and caches the fit under `.cache/motif/smplx/`. Use
`--fit-device cuda` for GPU fitting. To open a new generation or a single
model, pass its output directory or its NPZ file. Keep the SMPL-X model
and fitted mesh cache local.

## Inspect the dataset

Point the inspector at a local dataset directory containing
`motion_index.parquet`.

```sh
uv run motif-inspect --data-root ../motif_dataset_hf --split test --motion-id 00021
```

The command prints a real segment's caption variants, BVH frame interval,
and SMPL-X joint array shape. For Python use, import `MotifDataset` from
`motif`. Keep motion IDs as strings with leading zeroes.

## Train the baseline

Use an [official HumanML3D data setup](https://github.com/EricGuo5513/HumanML3D#how-to-obtain-the-data)
with `new_joint_vecs/`, `texts/`, `train.txt`, `val.txt`, `test.txt`,
`Mean.npy`, and `Std.npy`. Set `HML` to the local path. If you have access
to an unpacked HumanML3D-format dataset on the Hub, the fetch command returns
a snapshot path. Use `--subdir HumanML3D` for a nested directory.

```sh
HML=$(uv run --extra t2m motif-fetch-humanml3d \
  --repo-id "${HUMANML3D_DATASET_REPO:?Set the HumanML3D dataset ID}" \
  --revision "${HUMANML3D_DATASET_REVISION:?Set the HumanML3D commit or tag}")
```

Prepare MOTIF segments and their mirrors in the 20 Hz, 263-D HumanML3D body
representation, preserving the dataset split. The target skeleton comes from
`joints/000021.npy` or `new_joints/000021.npy` in the HumanML3D directory.
Pass the matching skeleton clip with `--reference-joints` if needed.

```sh
MOTIF_DATA=../motif_dataset_hf
uv run motif-prepare --data-root "$MOTIF_DATA" --humanml3d-root "$HML" \
  --out prepared/motif
```

To train the MOTIF GPT using the same tokenizer as the distributed
comparison, start from the shared VQ-VAE and its normalization files.

```sh
uv run --extra t2m motif-train gpt_vqmix_motif \
  --motif-features prepared/motif --vq "$MOTIF_DATA/weights/vqmix.pth" \
  --normalization "$MOTIF_DATA/weights" --device cuda --bf16 \
  --out runs/gpt_vqmix_motif
```

GPT runs default to 300,000 updates with batch size 128, seed 123 and a
learning rate of `1e-4` that decays at update 150,000. Train the HumanML3D
counterpart with `gpt_vqmix_humanml3d` and `--humanml3d-root "$HML"` in place
of `--motif-features`, using the same VQ and normalization.

To train a new shared VQ-VAE, run `motif-train vqmix` with both
`--humanml3d-root "$HML"` and `--motif-features prepared/motif`, the same
`--normalization` directory, `--device cuda`, and `--out runs/vqmix`. Then
pass `--vq runs/vqmix/weights.pth` to both GPT runs.

Use a fresh output directory for each run. Add `--resume` to continue from
its `checkpoint.pt`. To try a short run, pass
`--batch-size 2 --max-motions 8 --stop-after 2`.

## Tests and upstream code

Run `uv run python -m unittest discover -s tests`.

The package includes the upstream [T2M-GPT SMPL-X fork architecture](https://github.com/humanoidintelligence/t2m-gpt-smplx/tree/b8cdcf5d9c1b8ec2af6943a4592630dc35d60250)
with package-relative imports and device-neutral buffers. Motion feature
conversion is based on the [HumanML3D notebooks](https://github.com/EricGuo5513/HumanML3D/tree/9176e8fb446b71c7d2a725eb5cf6fec1ae3b3c23).
Their licenses are included alongside the respective source files in
[`src/motif/text_to_motion/_vendor/`](src/motif/text_to_motion/_vendor/).
