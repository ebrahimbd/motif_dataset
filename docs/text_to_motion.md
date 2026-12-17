# Text-to-motion training

Follow the [environment setup](../README.md#environment-setup) for text-to-motion
and extract the metadata, captions, and SMPL-X ZIPs as described in
[Dataset files](../README.md#dataset-files). Set `HUMANML3D_ROOT` to a local HumanML3D
feature directory containing split lists, motion vectors, captions, and the
reference skeleton clip. Set `T2M_STATS` to a directory containing the shared
`mean.npy` and `std.npy` used by the experiment.

Prepare MOTIF in the HumanML3D body representation (22 joints, 263 features,
20 Hz). The exporter produces both original and mirrored samples.

```sh
uv run --extra t2m motif-prepare --data-root data/MOTIF \
  --humanml3d-root "$HUMANML3D_ROOT" --out prepared/motif
```

Train the shared VQ-VAE on both datasets.

```sh
uv run --extra t2m motif-train vqmix --humanml3d-root "$HUMANML3D_ROOT" \
  --motif-features prepared/motif --normalization "$T2M_STATS" --out runs/vqmix
```

Train one GPT per dataset with the shared VQ-VAE frozen. To reuse the
experiment's tokenizer, substitute the supplied `vqmix.pth` for
`runs/vqmix/weights.pth`. The MOTIF GPT run used 300,000 steps, batch size 128,
seed 123, and bfloat16 autocast on CUDA. The commands below use the trainer's
default step, batch-size, and seed settings.

```sh
uv run --extra t2m motif-train gpt_vqmix_humanml3d \
  --humanml3d-root "$HUMANML3D_ROOT" --normalization "$T2M_STATS" \
  --vq runs/vqmix/weights.pth --out runs/gpt_vqmix_humanml3d

uv run --extra t2m motif-train gpt_vqmix_motif \
  --motif-features prepared/motif --normalization "$T2M_STATS" \
  --vq runs/vqmix/weights.pth --bf16 --out runs/gpt_vqmix_motif
```

For generation, place copies of the exported `weights.pth` files alongside the
shared `mean.npy` and `std.npy` in a local `weights/` directory. Use these names.

| Training run | Filename for generation |
| --- | --- |
| `vqmix` | `vqmix.pth` |
| `gpt_vqmix_humanml3d` | `gpt_vqmix_humanml3d.pth` |
| `gpt_vqmix_motif` | `gpt_vqmix_motif.pth` |

Generate both motions with the same prompt and seed.

```sh
uv run --extra t2m motif-generate --weights-dir weights --model both \
  --text "$(cat examples/turning_kick/prompt.txt)" --seed 340545875 \
  --out outputs/turning_kick
```

## Demo

![SMPL-X comparison with HumanML3D on the left and MOTIF on the right](../examples/turning_kick/comparison.gif)

[Watch the MP4](../examples/turning_kick/comparison.mp4) ·
[View the two NPZs and prompt](../examples/turning_kick/)

Both GPTs use the same prompt, seed, and VQ-VAE. They generate 22 body joints at
20 Hz. Hands and face stay neutral in the preview.

After placing the SMPL-X model as described in [Environment setup](../README.md#environment-setup),
run the viewer from the repository root and open the URL it prints.

```sh
uv run motif-view examples/turning_kick
```

To export the bundled motion as an MP4 and GIF, run the offline renderer.

```sh
uv run --extra render motif-render examples/turning_kick --gif
```

The text-to-motion implementation incorporates
[T2M-GPT](https://github.com/humanoidintelligence/t2m-gpt-smplx/tree/b8cdcf5d9c1b8ec2af6943a4592630dc35d60250)
and [HumanML3D](https://github.com/EricGuo5513/HumanML3D/tree/9176e8fb446b71c7d2a725eb5cf6fec1ae3b3c23)
code. The [upstream licenses](../src/motif/text_to_motion/_vendor/) are included.
