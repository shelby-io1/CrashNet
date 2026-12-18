# CrashNet RTA ANN Lab (Lab 3 / Lab 4)

CrashNet is a leakage-free road-traffic accident severity prediction project. It trains four distinct baseline deep-learning models for Lab 3, then trains a proposed attentive residual MLP plus three ablations for Lab 4. All models use the same stratified split, vocabularies, and metrics.

## Models

### Lab 3 baselines
- `mlp` — feed-forward dense network over learned embeddings and engineered time features.
- `tabnet` — sequential attentive feature selection for tabular data.
- `ft_transformer` — feature-token transformer with self-attention across input fields.
- `cnn1d` — 1D convolution over ordered feature embeddings.

The app comparisons show the trained neural-network models only. Accuracy is interpreted alongside Macro F1 and per-class recall because the Slight-injury class is much more common.

### Lab 4 proposed model and ablations
- `proposed` — residual MLP with feature-attention gating and class-balanced focal loss.
- `ablation_no_attention` — proposed model without feature-attention gating.
- `ablation_no_residual` — proposed model without residual connections.
- `ablation_plain_ce` — proposed model without focal loss (weighted cross-entropy instead).

Legacy/extra checkpoints (`baseline`, `tuned`, `cnn`, `improved`, `residual_mlp`, tree/linear models) are intentionally not part of this submission build.

## Run locally

Windows: run `run.bat`. Manually from PowerShell:

```powershell
python -m pip install -r requirements.txt
python -m src.train --epochs 60 --patience 12 --batch-size 256
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Restart the server after retraining so it reloads the new artifacts.

Lab 4 decoupled inference (loads saved artifacts only; no training):

```powershell
python -m src.inference --model proposed --sample "{}"
```

`ModelPredictor.predict(raw_input)` returns `prediction`, `confidence`, `probabilities`, `latency_ms`, `explanation`, and `model`.

## Repository structure

```text
configs/config.yaml                  training/split configuration
src/data_pipeline.py                 leakage-free preprocessing, split, vocab fit
src/metrics.py                       shared multi-metric evaluation
src/models.py                        baseline, proposed, and ablation architectures
src/train.py                         training + export of all Lab 3/4 artifacts
src/baselines/                       baseline model registry
src/inference.py                     decoupled Lab 4 inference + XAI-style drivers
app.py, static/, templates/          CrashNet web dashboard
artifacts/                           schema, preprocessor, split info, metrics, plots
saved_models/preprocessors/          fitted train-only preprocessor artifacts
saved_models/baselines/              four Lab 3 baseline weights
saved_models/proposed/               proposed model weights
saved_models/ablations/              Lab 4 ablation weights
saved_models/weights_manifest.json   weight inventory
experiments/                         Lab 3/4 CSV result tables
```

## Target and leakage policy

Target: `Accident_severity` — Slight Injury, Serious Injury, Fatal injury. The supplied file has 12,316 rows: approximately 84.6% Slight, 14.2% Serious, and 1.3% Fatal.

Inputs cover driver, vehicle, time, road, and environment fields. Casualty severity/descriptors, casualty count, vehicle count, collision type, and stated cause are excluded because they are outcomes or details recorded after the crash. Categories and time encodings are fitted on the training split only. Engineered time features (`time_sin`, `time_cos`, `is_weekend`, `is_night`, `is_rush_hour`) contain no post-crash information.

## Evaluation

Primary metric is validation/test **Macro F1**, with balanced accuracy, weighted F1, per-class precision/recall/F1, ROC-AUC (OvR), PR-AUC, confusion matrices, parameter counts, and per-sample latency also reported. Accuracy alone is misleading here because predicting only Slight injury already gives about 84.6% accuracy but 0 recall for Fatal and Serious injuries.

The test split is held out for final evaluation. Model selection uses validation Macro F1; the test split is used only after all training decisions are fixed.

## Literature and gap analysis

See [`docs/literature_and_gaps.md`](docs/literature_and_gaps.md) for the 2024–2026 literature table, consolidated gap statement, and pointers to the generated result tables.
