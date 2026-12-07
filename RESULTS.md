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
| v2 learning_rate_3e-4 | C | lr `3e-4` instead of `1e-3` | 20 / 20 | **0.615066** | 10m 50s | 9.7 MB | `runs/learning_rate_3e-4_maxvit` |
| **v2 dense 20×20 single** | Person A | dense penultimate grid; separate per-stage Linear→LN; 656 tokens | 12 / 20 | **0.648631** | 22m 01s train | 10.8 MB | `runs/maxvit_multilevel_dense20` |
| v2 3-model ensemble | shared | 0.6 × multilevel + 0.2 × baseline + 0.2 × 3e-4 | — | **0.642101** | — | 152.0 MB final | `runs/maxvit_multilevel_ensemble` |
| v2 multilevel single | teammate | `spatial_multilevel` features + 3e-4 | 19 / 20 | **0.635816** | 34m 19s | 9.9 MB | `runs/multilevel` |
| v2 2-model ensemble | shared | 0.4 × baseline + 0.6 × 3e-4 logit average | — | **0.629206** | — | 141.7 MB final | `runs/maxvit_ensemble` |

The v2 single-model final checkpoint (`runs/maxvit_tiny_512/model/final_model.pt`) is
**131,611,077 bytes (125.5 MiB)**.  The two-member spatial ensemble
(`runs/maxvit_ensemble/model/final_model.pt`) is **141,696,735 bytes (141.7 MB / 135.1
MiB)**.  The three-member multilevel ensemble
(`runs/maxvit_multilevel_ensemble/model/final_model.pt`) is **152,045,049 bytes
(152.0 MB / 145.0 MiB)**.  All are under 200,000,000 bytes.  Validation inference uses
encoder batch size 8; `predict.py` reads that from the config.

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

| Quantity | Baseline | 3e-4 single | Multilevel single | 3-model ensemble |
| --- | ---: | ---: | ---: | ---: |
| P (v2 validation) | 0.612335 | 0.615066 | 0.635816 | **0.642101** |
| R = (P−0.3)/0.7 | 44.6% | 45.0% | 48.0% | **48.9%** |
| Prediction points | 12/15 | 12/15 | 12/15 | **12/15** |
| P needed for 15/15 (R > 50%) | 0.65 | 0.65 | 0.65 | 0.65 |
| P needed to stay above 10/15 (R > 30%) | 0.51 | 0.51 | 0.51 | 0.51 |

The 3-model ensemble is only **0.008 below** the 15-point boundary (0.65), but still
inside the 12-point band on validation.  The hidden Test score may differ; treat this
as a validation estimate, not a guaranteed band.

## Person A — dense penultimate features (20×20)

The actual MaxViT-T stages at 512×512 are:

```text
penultimate: [B, 256, 32, 32] -> 1024 tokens native
final:       [B, 512, 16, 16] -> 256 tokens
```

Native 32×32 would give 1,280 tokens and a 9.4 GB training cache (plus 2.0 GB
validation), so the experiment uses an intermediate **20×20** penultimate grid
(400 tokens) via deterministic bilinear resampling.  Final stage stays 16×16.

Layout and model:

```text
final 16×16 (256 tokens, 512 ch)  -> Linear(512,256) -> LayerNorm -> +2-D pos + stage 0
pen   20×20 (400 tokens, 256 ch)  -> Linear(256,256) -> LayerNorm -> +2-D pos + stage 1
concat along tokens                -> 656 visual memory tokens
```

The penultimate channels are zero-padded to 512 in the cache so the existing
single-tensor trainer can be reused; the model slices the real 256 channels before
its own projection.  The cache key is
`..._spatial_multilevel_dense20_512_{train,val}.pt`; metadata and checkpoint
architecture record `final_tokens=256`, `penultimate_tokens=400`, grid 20, and
`layout=final_then_penultimate_padded_channels`.  The encoder is frozen and the
decoder remains 2 layers × 256.

| Quantity | Value |
| --- | ---: |
| Visual tokens | **656** |
| Train cache | **8.06 GB** (7.51 GiB) |
| Val cache | **1.68 GB** (1.56 GiB) |
| Feature extraction | 19m 27s |
| Training | 22m 01s (16 epochs, early stop; best epoch 12) |
| Best greedy validation | 0.644285 |
| **Beam-3 / lp-1.0 validation** | **0.648631** |
| Model params | 2,686,347 |
| Final model bytes | 132,290,513 (126.2 MiB) |
| Beam-3 inference, 2,500 images | 4m 07s |

Beam-3 result vs the shared targets: **+0.00305 over the strongest single
(0.645581)**, but **−0.00735 below the current ensemble (0.655976)**.  R =
(0.648631−0.3)/0.7 = **49.8%**, still just below the 0.65 (15/15) boundary.

Commands:

```bash
python3 scripts/prepare_features.py \
  --config configs/exp_maxvit_multilevel_dense20.yaml \
  --data-root /path/to/AIAA2205Project

python3 scripts/train.py \
  --config configs/exp_maxvit_multilevel_dense20.yaml \
  --data-root /path/to/AIAA2205Project \
  --output-dir runs/maxvit_multilevel_dense20

python3 scripts/predict_multilevel.py \
  --checkpoint runs/maxvit_multilevel_dense20/checkpoints/best.pt \
  --split validation --beam-size 3 --length-penalty 1.0 \
  --data-root /path/to/AIAA2205Project \
  --output runs/maxvit_multilevel_dense20/val_predictions/beam3.csv

python3 scripts/export_model.py \
  --checkpoint runs/maxvit_multilevel_dense20/checkpoints/best.pt
```

Qualitative checks against C's named errors:

| Image | Reference | A prediction | Verdict |
| --- | --- | --- | --- |
| `01802` | woman driving, talking on phone | man and woman in front of blue car | phone/driver missed |
| `00018` | man jumping in air | woman standing in front of building | action/subject missed |
| `00841` | pink motorbike parked | man in pink shirt next to pink motorcycle | color/object partly captured, subject wrong |
| `00409` | woman with back to camera in field | man and woman playing soccer | subject/action wrong |
| `00176` | woman playing harp | man in black hat sitting on pile of water | object/action wrong |
| `01675` | child in stroller in grass | little boy in red hat sitting in stroller | improved |
| `01575` | bananas on cloth | bird eating seeds | focus difference (bird is visible) |
| `00722` | man looking at painting of girl in blue dress | man looking at picture of painting on wall | relation captured, detail missed |

**Fixed 85-image subset:** C's `seed123_validation_error_analysis.csv` is not in
this workspace (only a Windows `D:/...` path was provided).  A local reconstruction
using this workspace's baseline and 3e-4 predictions (both < 0.30) yields **104**
images, not 85, so it is reported separately: dense A mean **0.306987**, 50/104 at
or above 0.30; baseline 0.180176 and 3e-4 0.182421.  Do not treat this as C's fixed
85.  Re-run with the CSV's IDs once it is copied into the repo.

## v2 multilevel features and the 3-model ensemble

The teammate's multi-level variant extracts the last **two** encoder stages, aligns the
shallower stage to the deeper grid, and concatenates their channels:

```text
MaxViT stage 3 + stage 4 -> 256 tokens × 768 channels
```

A single multilevel model with lr 3e-4 reaches **0.635816** (best epoch 19/20, 34m 19s),
which is already above every spatial single model.  The model is in
`runs/multilevel/checkpoints/best.pt`; the config is
`configs/exp_maxvit_multilevel.yaml`.

The best result combines it with the two spatial models:

| Member | Feature mode | Weight | Individual |
| --- | --- | ---: | ---: |
| multilevel (3e-4) | `spatial_multilevel` (768 ch) | 0.6 | 0.635816 |
| spatial baseline (1e-3) | `spatial` (512 ch) | 0.2 | 0.612335 |
| spatial 3e-4 | `spatial` (512 ch) | 0.2 | 0.615066 |
| **3-model ensemble** | mixed | 1.0 | **0.642101** |

The gain over the multilevel single is **+0.0063**.  Paired bootstrap over 2,500 images:
95% CI **[+0.0019, +0.0107]**, paired t = 2.79; the ensemble wins 25.5%, ties 52.3%,
loses 22.2%.  Weights were selected on validation.

The exported checkpoint stores **one shared MaxViT encoder + three bridge/decoder
heads** and is **152,045,049 bytes (145.0 MiB / 152.0 MB)**.  It was verified end-to-end:
`predict.py --final-model runs/maxvit_multilevel_ensemble/model/final_model.pt`
reproduces **0.642101** on all 2,500 validation images.  Inference takes about 3m 20s.

## v2 spatial 2-model ensemble (second-best)

The earlier two-member spatial ensemble remains available as a smaller alternative.

The two best single models share the same frozen MaxViT encoder and vocabulary, but
have different bridge/decoder weights:

| Member | Validation MiniLM |
| --- | ---: |
| v2 baseline (1e-3) | 0.612335 |
| v2 3e-4 | 0.615066 |

At generation time, each member produces a next-token logit vector; the vectors are
weighted, averaged, and argmax-decoded.  This is an **output-level ensemble**, not a
weight splice: each member is a complete model.

| Ensemble | Validation MiniLM | Final model |
| --- | ---: | ---: |
| weights 0.4 / 0.6 | **0.629206** | 141,696,735 bytes |
| equal weights | 0.627110 | (same structure) |

The weighted gain over the best single model is **+0.0141**.  A paired bootstrap over
the 2,500 images (equal-weight ensemble vs 3e-4) gives a 95% CI of
**[+0.0066, +0.0178]**, paired t = 4.34, with the ensemble winning 36.0% of images,
tying 35.5%, and losing 28.5%.  The 0.4/0.6 weights were selected on validation; the
equal-weight result is the more conservative estimate.

The exported ensemble was verified end-to-end: `predict.py --final-model
runs/maxvit_ensemble/model/final_model.pt` reproduces **0.629206** on all 2,500
validation images.  It uses one encoder and two decoders, about 3m 17s for validation
inference.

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

- **A (bridge):** the committed `bridge: linear` configuration was reproduced locally
  and scored only **0.517359** (best epoch 20), with training loss still ~2.09 — it is
  underfitting badly.  The reported teammate result of ~0.62 therefore cannot be this
  exact config; ask A for the `bridge:` line, `config.json`, and `run_info.json`.  If A
  used **Linear+LayerNorm without dropout**, that is a different bridge variant and
  should be tested explicitly.
- **B (decoder depth):** the one-layer config (`configs/exp_decoder_1layer.yaml`) has
  not been run yet.  Compare against 0.612335 on the same feature cache.
- Run the v2 A/B/C configs on the same MaxViT feature cache and compare against
  0.612335.
- If two v2 changes both help, test them jointly in a new run; do not splice weights
  from separate runs.
- Possible further gains: horizontal-flip/crop augmentation, a longer MaxViT training
  schedule, or an ensemble of complete models.  None is guaranteed to reach 0.65.
- Keep the Test split untouched until the final checkpoint and generation settings are
  frozen.
