# Shared Results

Metric: **mean cosine similarity between frozen `all-MiniLM-L6-v2` embeddings** of the
generated and reference validation descriptions, over all 2,500 validation images.
Higher is better.  Checkpoints are selected on this number only; Test is not used for
selection.

Evaluation command (independent re-score of the saved predictions):

```bash
python3 scripts/evaluate.py \
    --predictions runs/<experiment>/val_predictions/best.csv \
    --data-root /path/to/AIAA2205Project
```

## Comparison table

### v2 — MaxViT-T 512 encoder

| Experiment | Owner | Change from v2 baseline | Best epoch | Best val similarity | Runtime | Checkpoint | Run dir |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **v2 baseline** | shared | — (frozen MaxViT-T 512, Linear+LN+Dropout bridge, 2-layer decoder, lr 1e-3) | 19 / 20 | **0.612335** | 10m 28s | 9.7 MB | `runs/maxvit_tiny_512` |
| v2 bridge_linear |  | bridge `linear` (no LayerNorm/dropout) | — | — | — | — | `runs/bridge_linear_maxvit` |
| v2 decoder_1layer |  | 1 decoder layer | — | — | — | — | `runs/decoder_1layer_maxvit` |
| v2 learning_rate_3e-4 |  | lr `3e-4` instead of `1e-3` | — | — | — | — | `runs/learning_rate_3e-4_maxvit` |

The v2 final model (`runs/maxvit_tiny_512/model/final_model.pt`) is **131,611,077 bytes
(125.5 MiB)**, under the 200,000,000-byte course limit.  Validation inference uses
encoder batch size 8; `predict.py` reads that from the checkpoint config.

### v1 — EfficientNet-B0 encoder (historical, kept for comparison)

| Experiment | Change from v1 baseline | Best epoch | Best val similarity | Runtime | Final model | Run dir |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| v1 baseline | — (B0, lr 1e-3) | 15 / 19 | 0.557208 | 6m 23s | 23.4 MB | `runs/baseline` |
| v1 learning_rate_3e-4 | lr 3e-4 | 20 / 20 | 0.559249 | 6m 30s | 23.4 MB | `runs/learning_rate_3e-4` |

The v1 3e-4 vs 1e-3 difference (+0.002041) was **not statistically significant**:
paired bootstrap 95% CI `[−0.0047, +0.0087]`, paired t = 0.61, 3e-4 won 42.0% of images
and 1e-3 won 41.2%.  The v2 encoder produced a much larger improvement: **+0.0531**.

---

## v2 baseline learning curve

`runs/maxvit_tiny_512/metrics.jsonl` (20 epochs, best epoch 19; **bold ★** = new best):

![v2 learning curve](docs/images/maxvit_learning_curve.png)

| Epoch | Train loss | Val loss | Val similarity | Epoch time |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.3252 | 1.5189 | 0.4993 **★** | 34.2s |
| 2 | 2.4717 | 1.3335 | 0.5424 **★** | 31.7s |
| 3 | 2.3053 | 1.2867 | 0.5493 **★** | 29.4s |
| 4 | 2.2068 | 1.2539 | 0.5553 **★** | 32.4s |
| 5 | 2.1391 | 1.2146 | 0.5758 **★** | 29.2s |
| 6 | 2.0834 | 1.1639 | 0.5823 **★** | 31.7s |
| 7 | 2.0349 | 1.1698 | 0.5842 **★** | 29.7s |
| 8 | 1.9963 | 1.1520 | 0.5864 **★** | 30.5s |
| 9 | 1.9608 | 1.1358 | 0.5947 **★** | 29.3s |
| 10 | 1.9302 | 1.1270 | 0.5987 **★** | 29.4s |
| 11 | 1.9037 | 1.1285 | 0.5976 | 30.2s |
| 12 | 1.8815 | 1.1319 | 0.5971 | 30.6s |
| 13 | 1.8570 | 1.1131 | 0.6019 **★** | 29.8s |
| 14 | 1.8366 | 1.1147 | 0.6001 | 29.3s |
| 15 | 1.8193 | 1.1103 | 0.6017 | 30.3s |
| 16 | 1.8005 | 1.0991 | 0.6067 **★** | 29.0s |
| 17 | 1.7858 | 1.1072 | 0.6007 | 30.5s |
| 18 | 1.7707 | 1.1004 | 0.6018 | 29.2s |
| 19 | 1.7523 | 1.1103 | **0.6123 ★** | 29.0s |
| 20 | 1.7416 | 1.1004 | 0.6070 | 30.4s |

Observations for the report:

- The stronger encoder lifts the whole curve: v2 is already at 0.5758 by epoch 5, above
  the v1 best of 0.5572.
- Validation similarity keeps improving through epoch 19; epoch 20 is slightly lower,
  so the best checkpoint is epoch 19, not the last epoch.
- Validation loss bottoms out around 1.10; training loss continues to fall.  Selecting
  on MiniLM is still necessary — the lowest validation loss is not the best caption
  score.
- The v2 run takes about 30 s/epoch because the decoder attends to 256 visual tokens
  instead of 49, plus a heavier encoder feature cache.  Feature extraction itself is
  one-time (~2–5 min).

## Score context

With Q ≈ 0.3:

| Quantity | Value |
| --- | ---: |
| P (v2 validation) | 0.612335 |
| R = (P−0.3)/0.7 | **44.6%** |
| Prediction points (30% < R ≤ 50%) | **12 / 15** |
| P needed for 15/15 (R > 50%) | **0.65** |
| P needed to stay above 10/15 (R > 30%) | 0.51 |

The v2 model has a comfortable margin above the 10-point boundary and is 0.038 below
the 15-point boundary.  The hidden Test score may differ; treat these as validation
estimates.

## v2 qualitative examples

From `runs/maxvit_tiny_512/samples_best.json`:

| Reference | Generated | Cosine |
| --- | --- | ---: |
| a white and brown cat is laying on a red blanket. | a white cat is sleeping on a red blanket. | 0.851 |
| a woman in a black riding a brown horse in front of a white fence. | a woman in a black riding a brown horse. | 0.847 |
| a herd of black cows graze in a field. | a group of cows are walking through a field. | 0.711 |
| an orange cat is sitting on a blue chair. | a cat is sitting on a black chair with a purple tag in his lap. | 0.748 |
| a woman in a green shirt is climbing a rock wall. | a woman is jumping in the air in front of a stone wall. | 0.530 |
| a man in a white t-shirt and blue jeans is getting off a plane. | a group of people are standing in a parking lot. | −0.063 |

The hard cases are wrong actions/scenes and small-object confusions; the encoder change
clearly improved object/scene recognition, but it is not perfect.

---

## v1 historical notes

The v1 EfficientNet-B0 configurations are under `configs/legacy_b0/`; they use the B0
feature cache (`[N, 49, 320]`) and the original `runs/baseline` /
`runs/learning_rate_3e-4` artifacts.  Regularization was selected on validation in v1:

| Probe | dropout | weight decay | label smoothing | Best val similarity |
| --- | ---: | ---: | ---: | ---: |
| weak | 0.10 | 0.01 | 0.0 | 0.540377 |
| **adopted** | **0.25** | **0.05** | **0.1** | **0.557208** |
| strong | 0.30 | 0.10 | 0.1 | 0.549572 |

The v2 baseline inherited the adopted regularization.  The v1 experiment C result
(0.559249) is a useful negative result: changing only the learning rate did not
reliably improve the B0 model, while changing the encoder did.

---

## Notes for the next experiments

- Run the v2 A/B/C configs on the same MaxViT feature cache and compare against
  0.612335.
- If two v2 changes both help, test them jointly in a new run; do not splice weights
  from separate runs.
- Possible further gains: horizontal-flip/crop augmentation, a longer MaxViT training
  schedule, or an ensemble of complete models.  None is guaranteed to reach 0.65.
- Keep the Test split untouched until the final checkpoint and generation settings are
  frozen.
