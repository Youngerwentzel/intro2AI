# Shared Results

Metric: **mean cosine similarity between frozen `all-MiniLM-L6-v2` embeddings** of the
generated and reference validation descriptions, over all 2,500 validation images.
Higher is better.  Checkpoints are selected on this number only; Test is not used for
selection.

Evaluation command (independent re-score of the saved predictions):

```bash
python scripts/evaluate.py \
    --predictions runs/<experiment>/val_predictions/best.csv \
    --data-root /path/to/AIAA2205Project
```

## Comparison table

| Experiment | Owner | Change from baseline | Best epoch | Best val similarity | Runtime | Checkpoint | Run dir |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **baseline** | shared | — (frozen B0, Linear+LN+Dropout bridge, 2-layer decoder, lr 1e-3) | 15 | **0.557208** | 6m 23s | 9.4 MB | `runs/baseline` |
| bridge_linear |  | bridge `linear` (no LayerNorm/dropout) | — | — | — | — | `runs/bridge_linear` |
| decoder_1layer |  | 1 decoder layer | — | — | — | — | `runs/decoder_1layer` |
| learning_rate_3e-4 |  | lr `3e-4` | — | — | — | — | `runs/learning_rate_3e-4` |
| combined |  | only after A/B/C, e.g. 1 layer + 3e-4 | — | — | — | — | `runs/...` |

Rules: same feature cache (encoder weights + preprocessing), same data splits, same
seed/batch/epoch budget, fresh bridge+decoder per run, no Test usage.  Do not combine a
bridge from one run with a decoder from another.

Runtime excludes feature-cache construction (~1 min once) and export; it is the
training process wall time on one Apple M5 GPU (MPS) with cached features.

## Baseline learning curve

`runs/baseline/metrics.jsonl` (19 epochs run; early stopping after 4 checks without
improvement; **bold ★** = new best):

| Epoch | Train loss | Val loss | Val similarity | Epoch time | Unique predictions |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.7987 | 1.6212 | 0.4685 **★** | 22.2s | 1335 |
| 2 | 2.5741 | 1.4107 | 0.4988 **★** | 20.1s | 1423 |
| 3 | 2.3915 | 1.3356 | 0.5238 **★** | 19.0s | 1667 |
| 4 | 2.2904 | 1.2944 | 0.5193 | 18.0s | 1735 |
| 5 | 2.2184 | 1.2509 | 0.5363 **★** | 18.2s | 1711 |
| 6 | 2.1647 | 1.2140 | 0.5312 | 19.9s | 1781 |
| 7 | 2.1203 | 1.2356 | 0.5383 **★** | 20.8s | 1889 |
| 8 | 2.0805 | 1.2297 | 0.5466 **★** | 19.5s | 1834 |
| 9 | 2.0450 | 1.2048 | 0.5468 **★** | 19.1s | 1912 |
| 10 | 2.0186 | 1.1992 | 0.5503 **★** | 18.0s | 1981 |
| 11 | 1.9900 | 1.1982 | 0.5515 **★** | 19.1s | 1966 |
| 12 | 1.9675 | 1.1955 | 0.5424 | 18.8s | 1885 |
| 13 | 1.9436 | 1.1670 | 0.5515 | 19.6s | 1923 |
| 14 | 1.9225 | 1.1874 | 0.5501 | 19.3s | 1929 |
| 15 | 1.9038 | 1.1768 | **0.5572 ★** | 18.5s | 1991 |
| 16 | 1.8850 | 1.1783 | 0.5562 | 18.7s | 1916 |
| 17 | 1.8700 | 1.1810 | 0.5537 | 18.7s | 1988 |
| 18 | 1.8565 | 1.1813 | 0.5495 | 19.4s | 2027 |
| 19 | 1.8404 | 1.1772 | 0.5571 | 18.1s | 1987 |

Observations for the report: training loss keeps falling (3.80 → 1.84) while
validation loss bottoms out around epoch 13 and validation similarity plateaus near
0.55.  The best checkpoint is epoch 15, not the last epoch — selecting on validation
similarity matters.  Generated captions stay diverse (~2,000 unique descriptions out
of 2,500 validation images).

## Baseline regularization selection

Before freezing the baseline, three regularization settings were compared with the same
architecture/data/seed.  This is validation-based hyper-parameter selection, which the
assignment permits.

| Probe | dropout | weight decay | label smoothing | Best epoch | Best val similarity | Config |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| weak | 0.10 | 0.01 | 0.0 | 9 | 0.540377 | `configs/probes/weak_regularization.yaml` |
| **adopted** | **0.25** | **0.05** | **0.1** | **15** | **0.557208** | `configs/baseline.yaml` |
| strong | 0.30 | 0.10 | 0.1 | 11 | 0.549572 | `configs/probes/regularization_dropout0.30.yaml` |

The adopted setting also trains longer (19 epochs vs 13) and cuts overfitting: the weak
run reached train loss 0.53 by epoch 13, while the adopted run stays at 1.84 with a
lower validation loss.  `configs/probes/regularization_dropout0.25.yaml` is identical
to the baseline and is kept as a named record of the probe.

## Qualitative examples

`runs/baseline/samples_best.json` contains fixed examples plus the easiest/hardest
validation images (by per-image similarity).  Examples from the best checkpoint:

| Reference | Generated | Cosine |
| --- | --- | ---: |
| a white and brown cat is laying on a red blanket. | a white cat is laying on a red blanket. | 0.953 |
| a woman in a black riding a brown horse in front of a white fence. | a woman in a black jacket is riding a brown horse. | 0.798 |
| a woman in a green shirt is climbing a rock wall. | a man in a green jacket is riding a yellow scooter. | 0.084 |

The last row is a genuine failure mode (wrong action/scene), not an artifact of the
metric; see the full samples file for the hard cases.

## Notes for combining experiments

- Re-run the shared feature cache only if encoder weights or preprocessing change.
- Each run initializes a fresh bridge+decoder and keeps the same optimizer across
  epochs.
- When two experiments are within ~0.002, treat the difference as noise on this
  hardware unless a second seed confirms it.
- If two changes both help, test them jointly in a new run (e.g. 1 layer + 3e-4); do not
  splice weights from separate runs.
