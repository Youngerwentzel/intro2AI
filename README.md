# AIAA 2205 — Image Captioning (v2, MaxViT encoder)

A clean, reproducible training codebase for the course project "generate one English
description per image".  A **frozen pretrained image encoder** feeds a **trainable
bridge** and a **trainable Transformer decoder**, trained jointly on the caption loss
and selected on validation MiniLM similarity.

This branch is **v2**: the encoder is now
**MaxViT-Tiny at 512×512**, which raised validation MiniLM from **0.5572 → 0.6123**.
The original EfficientNet-B0 v1 setup is preserved under `configs/legacy_b0/` for the
report and for direct comparison.

```text
Image 512×512
  → frozen MaxViT-T 512 (ImageNet-1k)          [512, 16, 16]
  → 256 visual tokens                           [256, 512]
  → trainable bridge (Linear → LayerNorm → Dropout)  512 → 256
  → Transformer memory                          [256, 256]
  → trainable 2-layer pre-LN Transformer decoder (4 heads, FFN 512, dropout 0.25)
  → greedy caption
```

| Model | Validation MiniLM (2,500 images) | R = (P−0.3)/0.7 | Prediction points |
| --- | ---: | ---: | ---: |
| **v2 dense penultimate 20×20 single (Person A)** | **0.648631** | **49.8%** | **12/15** |
| v2 3-model ensemble: multilevel + baseline + 3e-4 (0.6 / 0.2 / 0.2) | 0.642101 | 48.9% | 12/15 |
| v2 multilevel single (3e-4) | 0.635816 | 48.0% | 12/15 |
| v2 2-model ensemble: baseline + 3e-4 (0.4 / 0.6) | 0.629206 | 47.0% | 12/15 |
| v2 single, lr 3e-4 | 0.615066 | 45.0% | 12/15 |
| v2 single baseline, lr 1e-3 | 0.612335 | 44.6% | 12/15 |
| v1 EfficientNet-B0 | 0.557208 | 36.7% | 12/15 |

The next band (15/15) requires **P > 0.65**; v2 is close but not there yet.  The report
and notebook are 21 of the 36 points, so keep those in proportion.

![v2 baseline learning curve](docs/images/maxvit_learning_curve.png)

> New to the project?  Read [docs/BEGINNERS.md](docs/BEGINNERS.md) first — it explains
> CSVs, the encoder/bridge/decoder, checkpoints, and every file in plain language.

See [RESULTS.md](RESULTS.md) for the per-epoch learning curve and experiment table.

---

## Repository layout

```text
baseline/
├── configs/
│   ├── baseline.yaml              # v2 reference: MaxViT-T 512
│   ├── exp_bridge_linear.yaml     # v2 experiment A: Linear vs Linear+LN+Dropout
│   ├── exp_decoder_1layer.yaml    # v2 experiment B: 1 vs 2 decoder layers
│   ├── exp_lr_3e-4.yaml           # v2 experiment C: lr 3e-4 vs 1e-3
│   └── legacy_b0/                 # v1 EfficientNet-B0 configs and probes (historical)
├── caption/                       # importable package (no side effects)
│   ├── config.py                  # typed YAML config + data-root discovery
│   ├── data.py                    # labels, tokenizer, vocabulary, dataset
│   ├── features.py                # frozen encoder, preprocessing, feature cache
│   ├── model.py                   # bridge, decoder, greedy generation
│   ├── ensemble.py                # output-level ensemble generation
│   ├── evaluator.py               # frozen MiniLM metric (course evaluation)
│   ├── pipeline.py                # feature loading, checkpoints, prediction I/O
│   ├── train.py                   # epoch loop, validation, early stopping
│   └── utils.py                   # device, seeds, logging, metadata
├── scripts/
│   ├── prepare_features.py        # build train/val feature caches
│   ├── train.py                   # run one experiment
│   ├── evaluate.py                # score a CSV with the course metric
│   ├── predict.py                 # validation/test inference from a checkpoint
│   ├── export_model.py            # bundle encoder+bridge+decoder (< 200 MB)
│   ├── export_ensemble.py         # bundle one encoder + several spatial decoders (< 200 MB)
│   ├── export_ensemble_multilevel.py  # multilevel + spatial ensemble (< 200 MB)
│   └── show_results.py            # print a saved run's score + examples
├── tests/self_test.py             # offline checks (optionally MiniLM/data)
├── docs/
│   ├── BEGINNERS.md               # plain-language intro: CSV, model, files
│   ├── SUBMISSION.md              # packaging checklist for the course ZIP
│   └── images/                    # committed learning-curve plots
├── features/                      # cached frozen-encoder features (gitignored)
├── runs/                          # one directory per experiment (gitignored)
├── requirements.txt
└── README.md
```

Course data and the `Text_Embedding_Model/` evaluator are **not** copied into this
repository.  Point the scripts at the instructor-provided `AIAA2205Project/` folder.

---

## Setup

Tested with Python 3.14 on macOS (Apple M5, MPS); CPU and CUDA also work.

```bash
cd baseline
python3 -m venv .venv && source .venv/bin/activate   # optional
python3 -m pip install -r requirements.txt
python3 tests/self_test.py                            # fast offline checks
```

### Locating the course data

The scripts need `Training/`, `Validation/`, `Test/`, `Training_Labels.csv`,
`Validation_Labels.csv`, `Text_Embedding_Model/`.  Precedence:

1. `--data-root /path/to/AIAA2205Project`
2. `AIAA_DATA_ROOT` environment variable
3. `data_root` in the YAML
4. auto-detection: `./data/AIAA2205Project`, `../AIAA2205Project`,
   `../intro2AI/AIAA2205Project`, `~/Desktop/AIAA2205Project`

Nothing is copied or modified inside the data folder.

---

## Quickstart

Run all commands from the repository root.

```bash
export DATA_ROOT=/path/to/AIAA2205Project

# 0) inspect the already-trained v2 reference run (no data or GPU needed)
python3 scripts/show_results.py

#    verify the metric and the data wiring
python3 tests/self_test.py --data-root "$DATA_ROOT" --with-minilm

# 1) precompute frozen MaxViT features (~2–5 min on MPS; ~3.8 GB on disk)
python3 scripts/prepare_features.py --config configs/baseline.yaml --data-root "$DATA_ROOT"

# 2) train a fresh v2 baseline copy (~10–11 min on MPS)
python3 scripts/train.py --config configs/baseline.yaml --data-root "$DATA_ROOT" \
    --output-dir runs/my_maxvit_baseline

# 3) rescore the best validation predictions independently
python3 scripts/evaluate.py \
    --predictions runs/my_maxvit_baseline/val_predictions/best.csv \
    --data-root "$DATA_ROOT"

# 4) export a self-contained checkpoint (encoder + bridge + decoder)
python3 scripts/export_model.py \
    --checkpoint runs/my_maxvit_baseline/checkpoints/best.pt

# 5) optional: build the highest-scoring 3-model ensemble
python3 scripts/export_ensemble_multilevel.py \
    --multilevel-checkpoint runs/multilevel/checkpoints/best.pt \
    --baseline-checkpoint runs/maxvit_tiny_512/checkpoints/best.pt \
    --lr3e4-checkpoint runs/learning_rate_3e-4_maxvit/checkpoints/best.pt \
    --weights 0.6,0.2,0.2

# 6) final Test inference (run only after the model/generation settings are frozen)
python3 scripts/predict.py \
    --final-model runs/maxvit_multilevel_ensemble/model/final_model.pt \
    --split test --data-root "$DATA_ROOT" --output test_predictions.csv
```

`prepare_features.py` is optional for training: `train.py` will build a missing cache
automatically.  Pre-building it once and sharing it saves every teammate several
minutes.

The reference run used in this README is `runs/maxvit_tiny_512/` (v2, 0.612335).  The
fresh run above is a new copy so the reference artifacts are not overwritten.

---

## Feature cache (why training is cheap)

The encoder is frozen, so its outputs are deterministic and can be computed once:

| Split | Shape | dtype | Size |
| --- | --- | --- | --- |
| Training | `[12000, 256, 512]` | float16 | 3.1 GB |
| Validation | `[2500, 256, 512]` | float16 | 0.66 GB |

`features/manifest.json` records the encoder name, preprocessing, tensor shape and a
**SHA-256 of the encoder weights**.  Loading a cache with a different encoder or
preprocessing raises an error instead of silently training on stale features.  The
trainer casts each batch to float32 before the bridge; the cache itself stays fp16.

The v2 encoder is MaxViT-T 512: 16×16 spatial positions, each with 512 channels.  The
legacy B0 cache (`[N, 49, 320]`) can coexist in `features/`; the filenames include the
encoder name and image size.

To share the cache within the team, copy `features/*.pt` between machines (or let each
teammate rebuild it).  Do **not** mix caches built with different encoder weights or
preprocessing.  Caches are gitignored because they are large and derived.

The Test split is never cached during training or model selection; `predict.py`
streams it through the encoder only at final-inference time.

---

## Configuration

Every run is fully described by one YAML file; the resolved config is written to
`runs/<name>/config.json`.  Edit YAML rather than code.

| Block | Key choices (v2 baseline) |
| --- | --- |
| `data` | `max_len: 36`, `min_freq: 2` (vocabulary from training captions only) |
| `encoder` | `maxvit_tiny_tf_512.in1k`, frozen, spatial `[256,512]`, 512×512, encoder batch 8, fp16 cache |
| `model` | `encoder_dim: 512`, `d_model: 256`, `nhead: 4`, `num_layers: 2`, `dim_feedforward: 512`, `dropout: 0.25`, `bridge: linear_ln_dropout`, `max_img_tokens: 256` |
| `train` | batch 32 (over cached features), AdamW lr 1e-3, weight decay 0.05, label smoothing 0.1, 100-step warmup, grad clip 1.0, 20 epochs, early-stop patience 4 |
| `generation` | greedy, max 25 new tokens, at least 1 token, `<UNK>` forbidden |
| `eval` | frozen `Text_Embedding_Model/`, MiniLM max length 64 |

Baseline rationale: the encoder is the only pretrained component and stays frozen, so
the 2.52 M trainable parameters (bridge + decoder) are learned purely from the 12,000
course training captions.  MaxViT-T 512 adds global attention to a convolutional
backbone and provides much richer object/scene features than B0; 256 tokens retain
spatial detail.  Pre-LN decoder layers keep constant-LR training stable; the 100-step
warmup avoids early divergence.  Dropout 0.25, weight decay 0.05 and label smoothing
0.1 were selected on validation during v1 and carried over.  No image augmentation is
used, keeping preprocessing deterministic across training/validation/inference.

The encoder and decoder are trained **jointly**: one caption loss, one AdamW optimizer,
updates to both the bridge and the decoder; the encoder is frozen.

### Command-line overrides

```bash
python3 scripts/train.py --config configs/baseline.yaml \
    --output-dir runs/my_try --epochs 12 --lr 5e-4 --batch-size 16 --device mps --seed 7
python3 scripts/train.py --config configs/baseline.yaml \
    --resume runs/my_try/checkpoints/latest.pt
```

Useful flags: `--force-features` (rebuild cache), `--overwrite` (replace an existing
run), `--resume [path]` (continue with model, optimizer and RNG state).

Note: `--batch-size` overrides the number of **cached-feature** training samples per
batch (`train.batch_size`), not the image encoder batch (`encoder.batch_size`, 8 for
512 px MaxViT).

---

## Controlled experiments (v2)

Each experiment copies `configs/baseline.yaml`, changes **one factor**, and writes its
own `runs/<experiment>/`.  Everything else — data, encoder, vocabulary, preprocessing,
optimizer, batch size, epochs, seed, validation procedure — stays fixed.

| ID | Owner | Config | Change vs v2 baseline | Trained modules |
| --- | --- | --- | --- | --- |
| baseline | shared | `configs/baseline.yaml` | — | bridge + decoder |
| A | | `configs/exp_bridge_linear.yaml` | `bridge: linear` (no LayerNorm/Dropout) | bridge + decoder |
| B | | `configs/exp_decoder_1layer.yaml` | `num_layers: 1` | bridge + decoder |
| C | | `configs/exp_lr_3e-4.yaml` | `lr: 3e-4` | bridge + decoder |

```bash
python3 scripts/train.py --config configs/exp_bridge_linear.yaml --data-root "$DATA_ROOT"
python3 scripts/train.py --config configs/exp_decoder_1layer.yaml --data-root "$DATA_ROOT"
python3 scripts/train.py --config configs/exp_lr_3e-4.yaml --data-root "$DATA_ROOT"
```

Rules for a fair comparison:

- Reuse the **same feature caches** (same encoder weights/preprocessing) and the same
  training/validation splits.
- Initialize a **fresh bridge and decoder** per experiment; never reinitialize between
  epochs.  `train.py` creates the model and optimizer once per run.
- Select on `best_val_similarity` only.  Do not use Test for selection.
- Do not splice a bridge from one run with a decoder from another; they were trained
  together.

The v1 EfficientNet-B0 experiment configs and their results are under
`configs/legacy_b0/` and in [RESULTS.md](RESULTS.md).  Keep the v1 and v2 runs separate.

---

## Ensemble — 3-member multilevel candidate

The strongest single model in this branch is the **dense 20×20 penultimate model** (0.648631). The best ensemble built locally is the **3-member output-level ensemble** below:

| Member | Feature mode | Individual validation | Weight |
| --- | --- | ---: | ---: |
| multilevel MaxViT (3e-4) | `spatial_multilevel` (768 channels) | 0.635816 | 0.6 |
| spatial baseline (1e-3) | `spatial` (512 channels) | 0.612335 | 0.2 |
| spatial 3e-4 | `spatial` (512 channels) | 0.615066 | 0.2 |
| **Ensemble** | mixed | **0.642101** | 1.0 |

At each generation step, each member produces its own next-token logits from its own
visual features; the logits are weighted and averaged, then argmax-decoded.  This is
**not** weight splicing: all three are complete, separately trained models sharing the
same frozen MaxViT encoder.  The multilevel member uses the last two encoder stages
(aligned and concatenated), while the two spatial members use the last stage only.

The gain over the best single model (0.635816) is **+0.0063**.  A paired bootstrap over
the 2,500 images gives a 95% CI of **[+0.0019, +0.0107]**, paired t = 2.79; the
ensemble wins on 25.5% of images, ties 52.3%, loses 22.2%.  The weights (0.6/0.2/0.2)
were selected on validation; that is model selection, not gradient fitting.

Build the single-file ensemble:

```bash
python3 scripts/export_ensemble_multilevel.py \
  --multilevel-checkpoint runs/multilevel/checkpoints/best.pt \
  --baseline-checkpoint runs/maxvit_tiny_512/checkpoints/best.pt \
  --lr3e4-checkpoint runs/learning_rate_3e-4_maxvit/checkpoints/best.pt \
  --weights 0.6,0.2,0.2
```

Output: `runs/maxvit_multilevel_ensemble/model/final_model.pt`,
**152,045,049 bytes (152.0 MB / 145.0 MiB)** — under the 200 MB course limit.  It stores
one shared encoder and three bridge/decoder heads.  It is over GitHub's 100 MB
normal-file limit, so share it via a Release asset or Drive, not git.

Run it exactly like a normal model:

```bash
python3 scripts/predict.py \
  --final-model runs/maxvit_multilevel_ensemble/model/final_model.pt \
  --split validation --data-root "$DATA_ROOT"

python3 scripts/predict.py \
  --final-model runs/maxvit_multilevel_ensemble/model/final_model.pt \
  --split test --data-root "$DATA_ROOT" --output test_predictions.csv
```

The exported file was verified end-to-end: it reproduces **0.642101** on all 2,500
validation images.  Inference takes about 3m 20s for the validation split on this M5
(encoder batch 8; three decoders per step).

### 2-member spatial ensemble (second-best)

If you want a smaller ensemble, the earlier spatial baseline + 3e-4 ensemble scores
**0.629206** with 0.4/0.6 weights and **0.627110** with equal weights.  Export it with:

```bash
python3 scripts/export_ensemble.py \
  --checkpoint-a runs/maxvit_tiny_512/checkpoints/best.pt \
  --checkpoint-b runs/learning_rate_3e-4_maxvit/checkpoints/best.pt \
  --weights 0.4,0.6
```

That checkpoint is `runs/maxvit_ensemble/model/final_model.pt`, 141,696,735 bytes.

---

## Run directory

```text
runs/maxvit_tiny_512/
├── config.json                 # fully resolved configuration
├── vocab.json                  # token list + special ids + min_freq
├── metrics.jsonl               # one JSON record per epoch
├── run_info.json               # versions, git commit, feature hashes, summary
├── samples_best.json           # fixed/easy/hard qualitative examples
├── checkpoints/
│   ├── latest.pt               # model + optimizer + RNG (resume)
│   └── best.pt                 # best validation similarity (export source)
├── val_predictions/
│   ├── best.csv                # image_id,description for the best epoch
│   └── latest.csv              # most recent validation predictions
└── model/
    └── final_model.pt          # encoder+bridge+decoder, < 200 MB (export)
```

The training checkpoint stores the architecture, vocabulary, generation settings,
feature-cache hashes and RNG state, so `--resume` and `export_model.py` reconstruct the
model exactly.  The final model additionally embeds the frozen encoder weights, so
inference needs no network access beyond `pip install -r requirements.txt`.

The v2 final model is **131,611,077 bytes (125.5 MiB)** — under the
200,000,000-byte course limit.  It is larger than GitHub's 100 MB normal-file limit, so
keep it out of git (a Release asset or Drive link is the right way to share it).

MaxViT at 512 px needs an encoder batch of **8** on a 16 GB MPS machine.  `predict.py`
now reads `encoder.batch_size` from the checkpoint config automatically; do not force
`--batch-size 64`.

---

## Evaluation protocol

The course metric is the mean cosine similarity between MiniLM sentence embeddings of
the generated and reference descriptions.  `caption/evaluator.py` reproduces the
notebook exactly: `AutoModel` last hidden state → attention-mask mean pooling → L2
normalisation → dot product → arithmetic mean.  The self-test on
`Validation_Predictions_Example.csv` returns the same **0.512660** as the provided
`eval.py`/notebook.

- Reference embeddings are computed once per process and cached.
- Validation captions are used for scoring/early stopping only, never for gradients.
- Test captions are not provided and Test images are used only for final inference.
- Greedy decoding never receives a reference prefix, never emits `<PAD>/<BOS>/<UNK>`,
  and always emits at least one token, so descriptions are non-empty.

Scores on Apple MPS can vary by tiny amounts between runs because some kernels are not
bitwise deterministic; the seed, data order and model initialization are fixed.

---

## Baseline results

See [RESULTS.md](RESULTS.md) for the full per-epoch table and the comparison table.

| Run | Encoder | Best epoch | Val MiniLM | Runtime | Best checkpoint | Final model |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **v2 dense 20×20 single (A)** | MaxViT-T 512, dense penultimate | 12 / 20 | **0.6486** | 22m 01s | 10.8 MB | **132.3 MB** |
| v2 3-model ensemble | multilevel + 2 spatial | — | 0.6421 | — | — | 152.0 MB |
| v2 multilevel single | MaxViT-T 512, multi-level | 19 / 20 | 0.6358 | 34m 19s | 9.9 MB | — |
| v2 2-model ensemble | MaxViT-T 512 + 2 decoders | — | 0.6292 | — | — | 141.7 MB |
| v2 single, lr 3e-4 | MaxViT-T 512 | 20 / 20 | 0.6151 | 10m 50s | 9.7 MB | 131.6 MB |
| v2 baseline | MaxViT-T 512 | 19 / 20 | 0.6123 | 10m 28s | 9.7 MB | 131.6 MB |
| v1 baseline | EfficientNet-B0 | 15 / 19 | 0.5572 | 6m 23s | 9.4 MB | 23.4 MB |
| v1 experiment C | EfficientNet-B0, lr 3e-4 | 20 / 20 | 0.5592 | 6m 30s | 9.4 MB | 23.4 MB |

The v1 C-vs-baseline difference was not statistically significant; see
[RESULTS.md](RESULTS.md).  v2 is the new best single model and is still in the 12/15
band (R = 44.6%); reaching 15/15 needs P > 0.65.

---

## Final submission

[docs/SUBMISSION.md](docs/SUBMISSION.md) maps this repository to the required
`Group_ID/` structure (`test_predictions.csv`, `report.pdf`, `code/`,
`model/final_model.pt`) and lists the final checks.  Use the v2 final model if it remains
the best on your validation runs.  Do not copy the course dataset,
`Text_Embedding_Model/`, feature caches, or the 131.6 MB checkpoint into git.

---

## Course constraints respected

- Only the provided training images/captions are used to fit parameters.
- Validation is used for model selection/early stopping, not for gradients.
- Test is touched only by `scripts/predict.py --split test` after selection.
- The encoder is a pretrained **image** encoder (MaxViT, ImageNet-1k; the legacy B0 is
  also ImageNet-1k).  No pretrained text decoder, image-captioning model,
  vision-language model, external image-caption data, or vision-language API is used.
- `all-MiniLM-L6-v2` is frozen, used only for scoring, and never back-propagated
  through or included in the generation model.
