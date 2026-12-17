# Text-to-motion training

Extract the metadata, captions, and SMPL-X ZIPs as described in the
[README](../README.md#dataset-files). Set `HUMANML3D_ROOT` to a local HumanML3D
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
