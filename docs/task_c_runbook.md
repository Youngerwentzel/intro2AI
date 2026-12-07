# Task C — verification and error analysis runbook

Branch: `member-c-verification` (commit `508c711` + the subset helper).
Everything runs on CPU; no training is involved.

## 1. What to get from the teammate

Drop these into `analysis/incoming/` (names are suggestions; say the word and I map them):

| File | What it is |
|---|---|
| `val_single_3e-4.csv` | `best.csv` validation predictions of the 3e-4 single model (0.645581) |
| `val_single_5e-4.csv` | validation predictions of the 5e-4 single model |
| `val_ensemble.csv` | `validation_predictions.csv` from the 0.5/0.5 ensemble (0.655976) |
| `ckpt_single_3e-4.pt` | its `checkpoints/best.pt` (for export / parity) |
| `ckpt_single_5e-4.pt` | its `checkpoints/best.pt` |
| `low85_ids.csv` | the fixed 85 `image_id` values (one column) |
| `per_image_scores.csv` | optional: her per-image analysis (derive the 85 ids if needed) |

Her `D:` paths are not mounted on this laptop, so the files have to be copied here.

## 2. Analysis: full mean, 85-image subset, error lists, preview

```powershell
cd C:\Users\User\intro2AI
$env:AIAA_DATA_ROOT = "C:\Users\User\Downloads\AIAA2205Project\AIAA2205Project"

.\.python\python\python.exe scripts\analyze_predictions.py `
  --prediction single_3e4=analysis\incoming\val_single_3e-4.csv `
  --prediction single_5e4=analysis\incoming\val_single_5e-4.csv `
  --prediction ensemble=analysis\incoming\val_ensemble.csv `
  --subset analysis\incoming\low85_ids.csv `
  --data-root $env:AIAA_DATA_ROOT `
  --output-dir analysis\c_report --preview 12 --write-low-subset
```

Outputs in `analysis/c_report/`:

- `joined.csv` — reference, every prediction, every per-image similarity, deltas.
- `worst_<last>.csv` and `dropped_by_<last>.csv` — the manual-review queues.
- `low_all_ids.csv` — images below 0.30 in every run (if you lack the 85 list).
- `preview_worst.jpg` — image + reference + each caption + similarity, for the
  subject / key-object / action check.
- `summary.json` — full means, subset means and `count >= 0.30`.

When A and B report, rerun with their CSVs added; keep `single_3e4` as the first
`--prediction` so every delta is against **0.645581**.

## 3. Export parity (0.5,0.5, same decoding as the scored run)

```powershell
.\.python\python\python.exe scripts\export_ensemble.py `
  --checkpoint-a analysis\incoming\ckpt_single_3e-4.pt `
  --checkpoint-b analysis\incoming\ckpt_single_5e-4.pt `
  --weights 0.5,0.5 --method probability `
  --beam-size 3 --length-penalty 1.0 `
  --output analysis\c_report\ensemble_final_model.pt

.\.python\python\python.exe scripts\verify_ensemble_export.py `
  --final-model analysis\c_report\ensemble_final_model.pt `
  --checkpoint-a analysis\incoming\ckpt_single_3e-4.pt `
  --checkpoint-b analysis\incoming\ckpt_single_5e-4.pt `
  --weights 0.5,0.5 --data-root $env:AIAA_DATA_ROOT --limit 64 --strict
```

The verifier must report `method_matches_probability_average: true`,
`source_weights_equal: [true, true]`, `bytes < 200000000`, and no failures.
`parity.exact_match_rate_probability_vs_logit` shows how much the two decoding
methods differ; it is **not** expected to be 1.0.

Note: the original `export_ensemble.py` only wrote logit averaging, which does not
reproduce the scored 0.655976 captions. `--method probability` (added on this branch)
fixes that; the submission artifact must be exported this way.

## 4. Manual review rubric

For each previewed image record three booleans plus a note:

1. **Subject correct** — the main person/animal/object matches the image.
2. **Key object correct** — the object that defines the scene (harp, phone, painting,
   motorcycle, bananas) is named.
3. **Action/relationship correct** — what the subject is doing, or how the two things
   relate (playing the harp, taking a photo, walking past the car).

Mark *reference-focus differences* separately: both captions can be right while the
reference talks about another visible thing (e.g. `validation_01575`, yellow bird vs
bananas). These are not model errors.

## 5. Report table (fill from `summary.json`)

| Candidate | Full val mean | 85-image mean | 85-image ≥ 0.30 | Subject/object/action notes |
|---|---:|---:|---:|---|
| 3e-4 single (0.645581) | | | | |
| 5e-4 single | | | | |
| 0.5/0.5 ensemble (0.655976) | | | | |
| A: dense 20×20 penultimate (0.648631) | 0.648631 | | | published by Person A, beam 3 / lp 1.0 |
| B: gated two-stage cross-attention | | | | implemented, training pending |
| A+B if both help | | | | |

Pick the final model on the **full validation mean**; use the 85-image subset and the
manual review to explain *why*, not to select.
