# Legacy v1 — EfficientNet-B0

These configs are the original v1 setup, preserved for comparison with the v2 MaxViT
model.  They are **not** the default on this branch.

| Run | Config | Best val MiniLM | Notes |
| --- | --- | ---: | --- |
| baseline | `baseline_b0.yaml` | 0.557208 | frozen B0, 49×320 tokens, 2-layer decoder, lr 1e-3 |
| bridge_linear | `exp_bridge_linear_b0.yaml` | — | planned experiment A (not run here) |
| decoder_1layer | `exp_decoder_1layer_b0.yaml` | — | planned experiment B (not run here) |
| learning_rate_3e-4 | `exp_lr_3e-4_b0.yaml` | 0.559249 | +0.002, not statistically significant |
| probes | `probes/*.yaml` | 0.5404 / 0.5572 / 0.5496 | regularization selection for v1 |

The v1 feature cache has shape `[N, 49, 320]` (about 434 MB total) and uses
`tf_efficientnet_b0.in1k` at 224×224.  The v2 branch uses
`maxvit_tiny_tf_512.in1k` at 512×512 with `[N, 256, 512]` features; the two caches live
side by side in `features/` and are selected by encoder name.

To reproduce a v1 run from the repository root:

```bash
python3 scripts/prepare_features.py \
  --config configs/legacy_b0/baseline_b0.yaml \
  --data-root /path/to/AIAA2205Project

python3 scripts/train.py \
  --config configs/legacy_b0/baseline_b0.yaml \
  --data-root /path/to/AIAA2205Project \
  --output-dir runs/baseline_b0_repro
```

The output dirs in the YAML point at the original runs (`runs/baseline`,
`runs/learning_rate_3e-4`, ...).  Use `--output-dir` for a fresh copy so the reference
artifacts are not overwritten.

See the top-level [RESULTS.md](../../RESULTS.md) for the v1 numbers and the v2
comparison.
