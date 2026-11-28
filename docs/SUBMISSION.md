# Submission checklist (course requirements)

The instructor's `README.md` requires one ZIP named `Group_ID.zip` containing a single
top-level folder `Group_ID/`:

```text
Group_ID/
├── test_predictions.csv
├── report.pdf
├── code/
│   ├── train_and_predict.py      # or train_and_predict.ipynb
│   ├── README.md
│   ├── requirements.txt
│   └── ... supporting modules
└── model/
    ├── final_model.pt
    └── README.md
```

Do **not** include the course dataset, `Text_Embedding_Model/`, feature caches, or the
LaTeX template sources.

## 1. Freeze the model and generation settings

Use validation results to choose the best run and the greedy settings.  Then, and only
then, touch Test:

```bash
export DATA_ROOT=/path/to/AIAA2205Project
python scripts/predict.py \
    --final-model runs/<best>/model/final_model.pt \
    --split test \
    --data-root "$DATA_ROOT" \
    --output test_predictions.csv
```

Checks performed by the script: one row per Test `.jpg`, `image_id` = filename stem,
no duplicate ids, no empty descriptions, UTF-8 CSV with header `image_id,description`
and no index column.

Expected Test count: **2,625** rows plus the header.

## 2. Verify the checkpoint

```bash
python scripts/export_model.py --checkpoint runs/<best>/checkpoints/best.pt
```

- The script refuses to export if the encoder weights do not match the feature-cache
  hash (override only with `--allow-encoder-mismatch`).
- It reloads the exported file, checks the encoder hash and completes a strict
  `load_state_dict` for both encoder and bridge/decoder.
- It enforces the **strictly < 200,000,000-byte** limit and prints the component sizes.
  The baseline is about 23 MB.

## 3. Assemble the folder

```bash
GROUP=Group_ID            # replace with the Canvas group number
mkdir -p "$GROUP/code" "$GROUP/model"

cp test_predictions.csv "$GROUP/"
cp report.pdf           "$GROUP/"          # compiled from the CVPR author kit
cp runs/<best>/model/final_model.pt "$GROUP/model/"
cp requirements.txt     "$GROUP/code/"

# code: copy the package + scripts + best config + README
cp -R caption  "$GROUP/code/"
cp -R scripts  "$GROUP/code/"
cp -R configs  "$GROUP/code/"
cp README.md   "$GROUP/code/README.md"
```

For `code/train_and_predict.py`, either provide a thin wrapper that documents the two
steps (train then predict), or rename a copy of the pipeline notebook if one is used.
The course requires the executable entry point plus environment specification; the
`caption/` package and `scripts/` are the supporting modules.

Add `model/README.md` describing how to load `final_model.pt`:

```python
import torch
from caption.model import build_model_from_architecture
from caption.data import CaptionVocabulary

payload = torch.load("final_model.pt", map_location="cpu", weights_only=False)
model = build_model_from_architecture(payload["architecture"])
model.load_state_dict(payload["model_state"])
vocab = CaptionVocabulary.from_dict(payload["vocabulary"])
```

`final_model.pt` contains `encoder_state` (timm `tf_efficientnet_b0.in1k`,
`features_only`), `model_state`, `architecture`, `config`, `vocabulary`, `generation`,
and the preprocessing image size.  Encoder preprocessing is the timm evaluation
transform recorded in the training config (bicubic resize to 256, center crop 224,
ImageNet mean/std).

## 4. Final checks (assign to a different member than the one who trained)

- [ ] `test_predictions.csv` has 2,625 data rows, exact header, unique stem ids, no
      empty text, UTF-8, no index column.
- [ ] `model/final_model.pt` exists, reloads strictly, is < 200,000,000 bytes.
- [ ] `report.pdf` is exactly four pages of main text plus contribution statement and
      references, compiled with `cvpr.sty` camera-ready style.
- [ ] `code/requirements.txt`, `code/README.md`, `model/README.md` are present.
- [ ] `Group_ID.zip` has one top-level `Group_ID/` folder and no dataset/evaluator.
- [ ] Contribution statement lists each member's concrete contribution.
