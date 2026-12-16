# CrashNet RTA ANN Lab

CrashNet trains and compares four neural-network architectures on the RTA Dataset: a feed-forward MLP, TabNet, FT-Transformer, and a 1D CNN. It then evaluates an improved MLP candidate on the same held-out split. This is an ANN lab project; the comparison models are all neural networks.

## Run locally

On Windows, run `run.bat`. To run manually from PowerShell:

```powershell
python -m pip install -r requirements.txt
python -m src.train
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

The training source is `RTA Dataset.csv`. Training writes the fitted vocabulary, model weights, metrics, and plots to `artifacts/`. Open [CrashNet](http://127.0.0.1:8000) after training. Restart the server after retraining so it loads the new models and schema.

## Target and features

The target is `Accident_severity`: Slight Injury, Serious Injury, or Fatal injury. The supplied file has 12,316 rows, with approximately 84.6% Slight, 14.2% Serious, and 1.3% Fatal cases. A majority-class reference is useful because overall accuracy can hide poor Fatal and Serious detection.

Inputs cover driver, vehicle, time, road, and environment fields. Casualty severity and descriptors, casualty count, vehicle count, collision type, and stated cause are excluded because they are outcomes or details recorded after the crash. Categories and time encodings are fitted from the training split only. The data is stratified into training, validation, and held-out test splits.

## Model comparison

The benchmark includes a baseline MLP, TabNet, FT-Transformer, and 1D CNN. The fifth model is an improved MLP candidate with changed width, dropout, optimizer settings, and validation-based checkpoint selection. All models train from scratch; none use pretrained weights.

The dashboard reports accuracy, Macro F1, weighted F1, per-class recall, confusion matrices, validation curves, and feature permutation importance. Macro F1 and Fatal/Serious recall help show when high accuracy comes mainly from predicting the majority class. The test split is reserved for final evaluation.
