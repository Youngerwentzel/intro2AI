# Beginner's guide

This page explains the project from zero: what a CSV is, how the model works, what each
file means, and what the numbers in the results mean.  You do not need to read it to run
the code, but it should make everything much less mysterious.

---

## 1. The project in one sentence

Given a photo, the model writes **one English sentence** describing it, for example:

```text
photo of a cat on a red blanket  →  "a white cat is laying on a red blanket."
```

The course gives us:

| Split | Images | Reference captions | What it is for |
| --- | ---: | --- | --- |
| Training | 12,000 | provided | the model learns from these |
| Validation | 2,500 | provided | we compare models and pick the best checkpoint |
| Test | 2,625 | hidden | used **once**, at the very end, to produce `test_predictions.csv` |

The score is **not** exact string matching.  A separate frozen model (MiniLM) turns both
sentences into vectors and measures how similar their meanings are (cosine similarity,
0 = unrelated, 1 = identical meaning).  The final score is the average over all images.

---

## 2. What is a `.csv` file?

CSV = **Comma-Separated Values**.  It is a plain-text spreadsheet: every line is a row,
and commas separate the columns.  The first line is the header (column names).

The training labels file `Training_Labels.csv` looks like this:

```csv
image_filename,description
train_00001.jpg,a brown and white dog is standing in the grass next to a blue tent.
train_00002.jpg,a dog and a cat are sitting under a table.
```

- Column 1 = image filename.
- Column 2 = the correct sentence for that image.

Our predictions file `best.csv` looks like this:

```csv
image_id,description
validation_00001,a man in a green jacket is riding a yellow scooter.
validation_00002,a woman in a black jacket is riding a brown horse.
```

- `image_id` is the filename **without** `.jpg`.
- These files open nicely in Numbers or Excel.  Double-clicking a `.csv` on macOS is
  usually enough, or run `open path/to/file.csv` in Terminal.

The file the instructor asks for, `test_predictions.csv`, uses exactly this second
format: one row per test image, columns `image_id,description`, no extra columns.

---

## 3. What the other file types mean

| Extension | Meaning |
| --- | --- |
| `.py` | Python source code.  You run it with `python3 file.py`. |
| `.yaml` | Settings file (indentation matters).  Experiments live in `configs/`. |
| `.csv` | Spreadsheet-like data, as explained above. |
| `.pt` | A PyTorch **checkpoint**: a binary file with model weights (the learned numbers), plus settings and vocabulary. |
| `.json` | Structured text data (like a small dictionary). |
| `.jsonl` | One JSON object per line — used for the per-epoch training log. |
| `.png` | Image.  `learning_curve.png` is a plot of training. |

A **model** is just a very large collection of numbers ("weights") plus code that says
how to combine them.  Training adjusts those numbers; a `.pt` file stores them.

---

## 4. How the model works (the mental picture)

Think of three workers:

1. **Encoder = the eyes.**  A pretrained image network (EfficientNet-B0) looks at the
   224×224 photo and produces a 7×7 grid of feature vectors.  Each vector has 320
   numbers describing what is in that part of the image.  Flattened, this is
   **49 tokens × 320 numbers**.  The encoder is **frozen**: its weights came from
   ImageNet pretraining and are never changed by us.
2. **Bridge = the translator.**  A small trainable network (Linear → LayerNorm →
   Dropout) converts each 320-number vector into a 256-number vector that the decoder
   understands.  Result: **49 × 256**.
3. **Decoder = the writer.**  A Transformer (2 layers, 4 attention heads) looks at the
   49 image vectors and at the words written so far, then predicts the next word.  It
   starts with a special `<BOS>` ("beginning of sentence"), writes one word at a time,
   and stops at `<EOS>` ("end of sentence").

The bridge and decoder are the **trainable** parts — about 2.45 million numbers.  They
are trained together, from scratch, using only the 12,000 course training captions.

### Words become numbers

Computers cannot compare the word "cat" directly, so we build a **vocabulary** from the
training captions.  Our vocabulary has **1,419 entries**:

| Token | ID | Meaning |
| --- | ---: | --- |
| `<PAD>` | 0 | padding, so a batch of sentences can have equal length |
| `<BOS>` | 1 | start of sentence |
| `<EOS>` | 2 | end of sentence |
| `<UNK>` | 3 | unknown word (seen fewer than 2 times in training) |
| `a`, `cat`, `sitting`, ... | 4... | normal words and punctuation |

A sentence like "a cat sits." becomes `[1, 4, 123, 456, 2]`.

### How training works

For every batch of images and their real captions:

1. Feed the image features and the real caption-so-far into the decoder.
2. The decoder predicts the next word at every position.
3. Compare predictions with the real next words using **cross-entropy loss**
   (lower = better).
4. Backpropagation computes how to nudge the bridge/decoder weights.
5. The optimizer (AdamW) nudges them a tiny amount.

This repeats for all 12,000 images = one **epoch** (375 batches of 32, or 188 batches
with our baseline batch size of 64).  Training for 20 epochs means the model sees the
training set 20 times.  We stop early if validation stops improving.

### How generation works

At inference time there is no real caption to copy.  We start with `<BOS>` and repeatedly
pick the most likely next word (**greedy decoding**), until `<EOS>` or a length limit.
The model never sees the reference caption during generation.

### Why "frozen" matters

The encoder is a pretrained ImageNet classifier backbone; the assignment allows
pretrained image encoders.  Freezing it:

- saves a lot of compute (we precompute its outputs once — see `features/`),
- prevents us from accidentally overfitting the encoder to 12,000 captions,
- makes every experiment use exactly the same visual features.

The MiniLM text model used for scoring is also frozen and is **never** used for training.

---

## 5. What the numbers mean

From `python3 scripts/show_results.py`:

| Number | Meaning | Good direction |
| --- | --- | --- |
| Train loss | cross-entropy on training batches | lower |
| Val loss | cross-entropy on validation images (diagnostic only) | lower |
| **Validation MiniLM** | average cosine similarity between generated and reference validation descriptions over 2,500 images | **higher** |
| Best epoch | epoch with the highest validation MiniLM | — |
| Parameters | number of trainable numbers | not a quality measure |

The baseline reached **0.557208** at epoch 15.  The provided example predictions score
**0.512660**, so the baseline is better than that example.  A perfect model would score
1.0, but different valid sentences rarely reach 1.0; 0.55 is a reasonable first
baseline for this task.

The validation loss can start rising while the MiniLM score still improves, which is why
we select the checkpoint by MiniLM similarity, not by the last epoch.

---

## 6. What every folder and file is

```text
caption-project/
├── README.md              project overview and commands
├── RESULTS.md             results tables (baseline + experiments A/B/C)
├── docs/
│   ├── BEGINNERS.md       this file
│   └── SUBMISSION.md      how to build Group_ID.zip for the instructor
├── requirements.txt       Python packages needed
├── configs/
│   ├── baseline.yaml      all baseline settings (the reference run)
│   ├── exp_bridge_linear.yaml
│   ├── exp_decoder_1layer.yaml
│   └── exp_lr_3e-4.yaml
├── caption/               the reusable Python package
│   ├── config.py          reads YAML, finds the data folder
│   ├── data.py            CSV loading, tokenizer, vocabulary, dataset
│   ├── features.py        frozen EfficientNet + feature cache
│   ├── model.py           bridge, Transformer decoder, greedy generation
│   ├── evaluator.py       frozen MiniLM metric
│   ├── pipeline.py        checkpoint save/load, prediction CSV writing
│   ├── train.py           training/validation loop, early stopping
│   └── utils.py           device, seeds, logging helpers
├── scripts/               commands you run
│   ├── prepare_features.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── export_model.py
│   └── show_results.py
├── tests/self_test.py     quick checks that nothing is broken
├── features/              generated: cached encoder outputs (NOT in git)
└── runs/                  generated: one folder per training run (NOT in git)
```

The course data lives outside this folder, usually:

```text
AIAA2205Project/
├── Training/                   12,000 .jpg images
├── Validation/                 2,500 .jpg images
├── Test/                       2,625 .jpg images (no labels)
├── Training_Labels.csv         image_filename, description
├── Validation_Labels.csv       image_filename, description
└── Text_Embedding_Model/       frozen MiniLM used for scoring
```

### Inside `runs/baseline/` (the baseline output)

| File | What it is |
| --- | --- |
| `config.json` | every setting used for this run |
| `vocab.json` | the 1,419-token vocabulary |
| `metrics.jsonl` | one line per epoch: losses, validation score, time |
| `run_info.json` | summary: versions, git commit, best score, feature hashes |
| `samples_best.json` | example captions, including the hardest cases |
| `learning_curve.png` | the plot shown in RESULTS.md |
| `checkpoints/latest.pt` | model + optimizer + RNG state, for resuming |
| `checkpoints/best.pt` | weights of the best validation epoch |
| `val_predictions/best.csv` | generated validation captions (2,500 rows) |
| `model/final_model.pt` | encoder + bridge + decoder bundled, for submission/inference |

`features/` holds the precomputed encoder outputs (`[12000, 49, 320]` for training and
`[2500, 49, 320]` for validation, stored as float16).  They are about 434 MB, so they are
not uploaded to GitHub; the script can rebuild them in about a minute.

---

## 7. What happens when you run training

```bash
python3 scripts/train.py --config configs/baseline.yaml --data-root /path/to/AIAA2205Project
```

1. Read the two label CSVs and check every image file exists.
2. Build the vocabulary **from training captions only**.
3. Load (or build) the cached encoder features in `features/`.
4. Create the bridge + decoder **once**, and the optimizer once.
5. For each epoch: shuffle the 12,000 training images, update the weights, then
   generate captions for all 2,500 validation images.
6. Score those captions with MiniLM; save `latest.pt` every epoch and `best.pt` when the
   score improves; stop after 4 checks without improvement.
7. After training, reload `best.pt`, regenerate validation captions, and write
   `val_predictions/best.csv`, `samples_best.json`, `run_info.json`.

`scripts/export_model.py` then bundles the frozen encoder, bridge and decoder into one
`final_model.pt` (23.4 MB, under the 200 MB course limit).

---

## 8. The commands you will actually use

```bash
cd /Users/youngerwentzel/intro2AI/caption-project

# show the saved baseline result in the terminal
python3 scripts/show_results.py

# open the learning-curve image
open runs/baseline/learning_curve.png

# open the validation predictions as a spreadsheet
open runs/baseline/val_predictions/best.csv

# independently re-score the saved predictions
python3 scripts/evaluate.py \
    --predictions runs/baseline/val_predictions/best.csv \
    --data-root /Users/youngerwentzel/intro2AI/intro2AI/AIAA2205Project

# train a fresh copy into a new folder (takes ~6 minutes, reuses cached features)
python3 scripts/train.py \
    --config configs/baseline.yaml \
    --data-root /Users/youngerwentzel/intro2AI/intro2AI/AIAA2205Project \
    --output-dir runs/my_first_run

# summarise your own run
python3 scripts/show_results.py --run runs/my_first_run
```

---

## 9. Glossary

| Term | Plain meaning |
| --- | --- |
| **Image encoder** | Neural network that turns an image into feature vectors. |
| **Frozen** | Weights do not change during training. |
| **Bridge** | Small trainable layer connecting encoder output to decoder input. |
| **Decoder** | Network that writes the caption one word at a time. |
| **Transformer** | Neural architecture based on attention; good at sequences. |
| **Attention** | Mechanism that lets the decoder look at relevant image/word positions. |
| **Token** | A word/punctuation piece stored as an integer ID. |
| **Vocabulary** | The fixed list of all known tokens and their IDs. |
| **Epoch** | One full pass over the training set. |
| **Batch** | A small group of images processed together (64 here). |
| **Loss** | A number measuring how wrong the predictions are; training tries to lower it. |
| **Checkpoint** | A saved `.pt` file with model weights and metadata. |
| **Inference** | Running a trained model to produce captions (no weight updates). |
| **Greedy decoding** | Always pick the single most likely next word. |
| **MiniLM** | Frozen sentence-embedding model used only for scoring. |
| **Cosine similarity** | Similarity of two vectors: 0 unrelated, 1 identical direction. |

If something here is still unclear, open an issue or ask — the goal is that every group
member can explain the method in the report.
