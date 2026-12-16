"""Train baselines, proposed model, and ablations; export Lab 3/4 artifacts."""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from src.data_pipeline import run as prepare_data
from src.metrics import evaluate_predictions, count_params, measure_latency_ms, CLASSES, CLASS_NAMES
from src.models import make_model, get_loss, MODEL_NAMES, MODEL_DESCRIPTIONS, EVALUATION_NAMES, MODEL_CONFIG
from src.preprocess import ARTIFACTS, ROOT, write_json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 42
BASELINE_IDS = ["mlp", "tabnet", "ft_transformer", "cnn1d"]
PROPOSED_ID = "proposed"
ABLATION_IDS = ["proposed", "ablation_no_attention", "ablation_no_residual", "ablation_plain_ce"]
ABLATION_LABELS = {
    "proposed": "A: Full proposed model",
    "ablation_no_attention": "B: w/o feature attention gating",
    "ablation_no_residual": "C: w/o residual connections",
    "ablation_plain_ce": "D: w/o focal loss (weighted CE)",
}


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_loader(cat, num, y, batch_size, shuffle=False, sampler=None):
    ds = TensorDataset(torch.from_numpy(cat), torch.from_numpy(num), torch.from_numpy(y.astype(np.int64)))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle and sampler is None, sampler=sampler)


def probs_from_loader(model, loader, device="cpu"):
    model.eval()
    out = []
    with torch.inference_mode():
        for cat, num, _ in loader:
            out.append(model(cat.to(device), num.to(device)).softmax(1).cpu().numpy())
    return np.concatenate(out, axis=0)


def fit(model_id, matrices, labels, vocab_sizes, numeric_dim, args, device="cpu"):
    set_seed(SEED)
    model = make_model(model_id, vocab_sizes, len(CLASSES), numeric_dim=numeric_dim).to(device)
    (tr_cat, tr_num), (va_cat, va_num), _ = matrices
    y_tr, y_va, _ = labels
    class_weights = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_tr)
    cw = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = get_loss(model_id, cw, gamma=args.focal_gamma, label_smoothing=args.label_smoothing)

    # Use class-weighted/focal loss for imbalance. (Avoid sampler+weights double-correction.)
    train_loader = to_loader(tr_cat, tr_num, y_tr, args.batch_size, shuffle=True, sampler=None)
    val_loader = to_loader(va_cat, va_num, y_va, batch_size=512)

    lr = args.learning_rate * (0.8 if model_id.startswith("ablation_") else 1.0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    best_score, best_state, best_epoch, history = -1.0, None, 0, []
    bad = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        n = 0
        for cat, num, yb in train_loader:
            cat, num, yb = cat.to(device), num.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(cat, num)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(yb)
            n += len(yb)
        sched.step()
        val_probs = probs_from_loader(model, val_loader, device)
        val_pred = val_probs.argmax(1)
        score = f1_score(y_va, val_pred, average="macro", zero_division=0)
        acc = accuracy_score(y_va, val_pred)
        history.append({"epoch": epoch, "train_loss": total / max(n, 1), "val_macro_f1": float(score), "val_accuracy": float(acc), "lr": float(opt.param_groups[0]["lr"])})
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            bad = 0
        else:
            bad += 1
        print(f"{model_id:24s} epoch {epoch:02d}/{args.epochs} val_macro_f1={score:.4f} val_acc={acc:.4f} best={best_score:.4f}", flush=True)
        if bad >= args.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch, best_score


def save_plots(out_dir: Path, results: dict, histories: dict, ablation_rows=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [k for k in results.keys() if k != "majority"]
    # comparison
    labels = names
    x = np.arange(len(labels))
    metrics = ["accuracy", "macro_f1", "weighted_f1"]
    fig, ax = plt.subplots(figsize=(max(8, len(labels)*1.3), 4.5))
    width = 0.25
    for i, m in enumerate(metrics):
        ax.bar(x + (i-1)*width, [results[n].get(m,0) for n in labels], width, label=m)
    ax.set_xticks(x); ax.set_xticklabels([EVALUATION_NAMES.get(n,n) for n in labels], rotation=20, ha='right')
    ax.set_ylim(0,1); ax.legend(); ax.set_title('Model comparison (test)')
    fig.tight_layout(); fig.savefig(out_dir/'model_comparison.png', dpi=160); plt.close(fig)

    # confusion matrices
    for name, res in results.items():
        cm = np.array(res["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(4.8,4.2))
        im = ax.imshow(cm, cmap='Blues')
        ax.set_xticks(range(len(CLASS_NAMES))); ax.set_xticklabels(CLASS_NAMES, rotation=20, ha='right')
        ax.set_yticks(range(len(CLASS_NAMES))); ax.set_yticklabels(CLASS_NAMES)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i,j]), ha='center', va='center', color='black', fontsize=9)
        ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(EVALUATION_NAMES.get(name,name))
        fig.tight_layout(); fig.savefig(out_dir/f'{name}_confusion.png', dpi=160); plt.close(fig)

    # histories
    for name, hist in histories.items():
        if not hist: continue
        epochs = [h['epoch'] for h in hist]
        fig, ax1 = plt.subplots(figsize=(5.5,3.5))
        ax1.plot(epochs, [h['train_loss'] for h in hist], label='train_loss')
        ax1.set_xlabel('Epoch'); ax1.set_ylabel('Train loss')
        ax2 = ax1.twinx()
        ax2.plot(epochs, [h['val_macro_f1'] for h in hist], label='val_macro_f1', color='orange')
        ax2.set_ylabel('Val macro F1'); ax2.set_ylim(0,1)
        ax1.set_title(EVALUATION_NAMES.get(name,name))
        fig.tight_layout(); fig.savefig(out_dir/f'{name}_history.png', dpi=160); plt.close(fig)

    # ablation plot
    if ablation_rows:
        fig, ax = plt.subplots(figsize=(7,4))
        names = [r['variant'] for r in ablation_rows]
        vals = [r['macro_f1'] for r in ablation_rows]
        ax.barh(names, vals, color=['#2a9d8f','#e9c46a','#f4a261','#e76f51'][:len(names)])
        ax.set_xlabel('Macro F1 (test)'); ax.set_title('Ablation study (proposed model)')
        for i,v in enumerate(vals): ax.text(v+0.002, i, f'{v:.3f}', va='center')
        fig.tight_layout(); fig.savefig(out_dir/'ablation_comparison.png', dpi=160); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, default=ROOT)
    p.add_argument('--artifacts', type=Path, default=ARTIFACTS)
    p.add_argument('--epochs', type=int, default=35)
    p.add_argument('--patience', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--learning-rate', type=float, default=0.001)
    p.add_argument('--weight-decay', type=float, default=0.003)
    p.add_argument('--focal-gamma', type=float, default=1.5)
    p.add_argument('--label-smoothing', type=float, default=0.02)
    p.add_argument('--max-rows', type=int, default=0, help='debug: limit rows')
    args = p.parse_args()

    schema, dataset, vocabs, matrices, labels = prepare_data(args.data_dir, args.artifacts)
    (tr_cat, tr_num), (va_cat, va_num), (te_cat, te_num) = matrices
    y_tr, y_va, y_te = labels
    vocab_sizes = [len(vocabs[name]) for name in vocabs]
    numeric_dim = tr_num.shape[1]

    # loaders for eval
    test_loader = to_loader(te_cat, te_num, y_te, batch_size=512)
    val_loader = to_loader(va_cat, va_num, y_va, batch_size=512)
    sample_cat = torch.from_numpy(te_cat[:1])
    sample_num = torch.from_numpy(te_num[:1])

    results = {}
    histories = {}
    manifest = {"project": "CrashNet", "seed": SEED, "models": []}

    # Train baselines
    for model_id in BASELINE_IDS:
        model, hist, best_epoch, best_val = fit(model_id, matrices, labels, vocab_sizes, numeric_dim, args)
        probs = probs_from_loader(model, test_loader)
        latency = measure_latency_ms(model, sample_cat, sample_num)
        metrics = evaluate_predictions(y_te, probs, latency_ms_per_sample=latency, param_count=count_params(model))
        metrics["best_epoch"] = best_epoch
        metrics["best_val_macro_f1"] = float(best_val)
        metrics["history"] = hist
        results[model_id] = metrics
        histories[model_id] = hist
        out = args.artifacts / f"{model_id}.pt"
        torch.save({"model_id": model_id, "vocab_sizes": vocab_sizes, "numeric_dim": numeric_dim, "state_dict": model.state_dict()}, out)
        manifest["models"].append({"name": model_id, "file": str(out.name), "params": count_params(model), "best_epoch": best_epoch, "best_val_macro_f1": float(best_val), "task": "baseline"})
        print(f"DONE {model_id} test_macro_f1={metrics['macro_f1']:.4f} acc={metrics['accuracy']:.4f}", flush=True)

    # Proposed
    model, hist, best_epoch, best_val = fit(PROPOSED_ID, matrices, labels, vocab_sizes, numeric_dim, args)
    probs = probs_from_loader(model, test_loader)
    latency = measure_latency_ms(model, sample_cat, sample_num)
    metrics = evaluate_predictions(y_te, probs, latency_ms_per_sample=latency, param_count=count_params(model))
    metrics["best_epoch"] = best_epoch
    metrics["best_val_macro_f1"] = float(best_val)
    metrics["history"] = hist
    results[PROPOSED_ID] = metrics
    histories[PROPOSED_ID] = hist
    torch.save({"model_id": PROPOSED_ID, "vocab_sizes": vocab_sizes, "numeric_dim": numeric_dim, "state_dict": model.state_dict()}, args.artifacts / f"{PROPOSED_ID}.pt")
    manifest["models"].append({"name": PROPOSED_ID, "file": f"{PROPOSED_ID}.pt", "params": count_params(model), "best_epoch": best_epoch, "best_val_macro_f1": float(best_val), "task": "proposed"})

    # majority
    majority = int(np.bincount(y_tr).argmax())
    maj_probs = np.zeros((len(y_te), len(CLASSES)), dtype=np.float32)
    maj_probs[:, majority] = 1.0
    results["majority"] = evaluate_predictions(y_te, maj_probs)
    results["majority"]["note"] = "Always predicts the most common training class"

    # Ablations
    ablation_rows = []
    ablation_results = {}
    for aid in ABLATION_IDS:
        if aid == "proposed":
            m = results[PROPOSED_ID]
            ablation_results[aid] = m
        else:
            model, hist, best_epoch, best_val = fit(aid, matrices, labels, vocab_sizes, numeric_dim, args)
            probs = probs_from_loader(model, test_loader)
            latency = measure_latency_ms(model, sample_cat, sample_num)
            m = evaluate_predictions(y_te, probs, latency_ms_per_sample=latency, param_count=count_params(model))
            m["best_epoch"] = best_epoch
            m["best_val_macro_f1"] = float(best_val)
            m["history"] = hist
            ablation_results[aid] = m
            histories[aid] = hist
            torch.save({"model_id": aid, "vocab_sizes": vocab_sizes, "numeric_dim": numeric_dim, "state_dict": model.state_dict()}, args.artifacts / f"{aid}.pt")
            manifest["models"].append({"name": aid, "file": f"{aid}.pt", "params": count_params(model), "best_epoch": best_epoch, "best_val_macro_f1": float(best_val), "task": "ablation"})
        ablation_rows.append({
            "variant": ABLATION_LABELS.get(aid, aid),
            "model_id": aid,
            "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"],
            "fatal_recall": m["per_class"]["Fatal injury"]["recall"],
            "serious_recall": m["per_class"]["Serious Injury"]["recall"],
            "latency_ms": m.get("latency_ms_per_sample"),
        })

        # feature importance (permutation) for proposed
    rng = np.random.default_rng(SEED)
    sd = torch.load(args.artifacts/f'{PROPOSED_ID}.pt', map_location='cpu', weights_only=True)
    proposed_model = make_model(PROPOSED_ID, sd['vocab_sizes'], len(CLASSES), numeric_dim=sd.get('numeric_dim', numeric_dim))
    proposed_model.load_state_dict(sd['state_dict']); proposed_model.eval()
    base_probs = probs_from_loader(proposed_model, test_loader)
    base_f1 = f1_score(y_te, base_probs.argmax(1), average='macro', zero_division=0)
    importances = []
    for i, name in enumerate(vocabs.keys()):
        cat_copy = te_cat.copy()
        rng.shuffle(cat_copy[:, i])
        loader = to_loader(cat_copy, te_num, y_te, batch_size=512)
        p = probs_from_loader(proposed_model, loader)
        f1 = f1_score(y_te, p.argmax(1), average='macro', zero_division=0)
        label = next((f['label'] for f in schema['features'] if f['name']==name), name)
        importances.append({"feature": name, "label": label, "delta_macro_f1": float(base_f1 - f1)})
    importances.sort(key=lambda x: x['delta_macro_f1'], reverse=True)

    # save metrics/artifacts
    metrics_out = {
        "evaluation_split": "test",
        "test_distribution": dataset["splits"]["test"]["class_distribution"],
        "classes": schema["classes"],
        "models": results,
        "ablations": ablation_results,
        "ablation_rows": ablation_rows,
        "feature_importance": importances,
        "training_config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()} | {"seed": SEED},
    }
    write_json(args.artifacts / 'metrics.json', metrics_out)
    write_json(args.artifacts / 'manifest.json', manifest)
    # also to required saved_models
    sm = ROOT / 'saved_models'
    for sub in ['preprocessors', 'baselines', 'proposed', 'ablations']:
        (sm / sub).mkdir(parents=True, exist_ok=True)
    write_json(sm / 'weights_manifest.json', manifest)
    # copy key files
    import shutil
    for name in BASELINE_IDS:
        src = args.artifacts / f'{name}.pt'
        if src.exists(): shutil.copy2(src, sm/'baselines'/src.name)
    for name in [PROPOSED_ID] + [a for a in ABLATION_IDS if a != PROPOSED_ID]:
        src = args.artifacts / f'{name}.pt'
        if src.exists():
            shutil.copy2(src, sm/('proposed' if name==PROPOSED_ID else 'ablations')/src.name)

    # experiments csvs
    exp = ROOT / 'experiments'
    exp.mkdir(exist_ok=True)
    import csv
    with (exp/'lab3_baselines_table.csv').open('w', newline='', encoding='utf-8') as f:
        cols = ['model','accuracy','balanced_accuracy','macro_f1','weighted_f1','roc_auc_ovr','pr_auc_macro','fatal_recall','serious_recall','slight_recall','param_count','latency_ms_per_sample','best_epoch']
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for name in BASELINE_IDS + ['majority']:
            m = results[name]
            w.writerow({
                'model': name,
                'accuracy': m.get('accuracy'), 'balanced_accuracy': m.get('balanced_accuracy'),
                'macro_f1': m.get('macro_f1'), 'weighted_f1': m.get('weighted_f1'),
                'roc_auc_ovr': m.get('roc_auc_ovr'), 'pr_auc_macro': m.get('pr_auc_macro'),
                'fatal_recall': m.get('per_class',{}).get('Fatal injury',{}).get('recall'),
                'serious_recall': m.get('per_class',{}).get('Serious Injury',{}).get('recall'),
                'slight_recall': m.get('per_class',{}).get('Slight Injury',{}).get('recall'),
                'param_count': m.get('param_count'), 'latency_ms_per_sample': m.get('latency_ms_per_sample'),
                'best_epoch': m.get('best_epoch')
            })
    with (exp/'lab4_master_comparison.csv').open('w', newline='', encoding='utf-8') as f:
        cols = ['model','accuracy','macro_f1','weighted_f1','fatal_recall','serious_recall','slight_recall','roc_auc_ovr','pr_auc_macro','param_count','latency_ms_per_sample']
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for name in BASELINE_IDS + [PROPOSED_ID, 'majority']:
            m = results.get(name, {})
            w.writerow({'model':name,'accuracy':m.get('accuracy'),'macro_f1':m.get('macro_f1'),'weighted_f1':m.get('weighted_f1'),
                        'fatal_recall':m.get('per_class',{}).get('Fatal injury',{}).get('recall'),
                        'serious_recall':m.get('per_class',{}).get('Serious Injury',{}).get('recall'),
                        'slight_recall':m.get('per_class',{}).get('Slight Injury',{}).get('recall'),
                        'roc_auc_ovr':m.get('roc_auc_ovr'),'pr_auc_macro':m.get('pr_auc_macro'),
                        'param_count':m.get('param_count'),'latency_ms_per_sample':m.get('latency_ms_per_sample')})
    with (exp/'lab4_ablation_table.csv').open('w', newline='', encoding='utf-8') as f:
        cols = ['variant','model_id','accuracy','macro_f1','weighted_f1','fatal_recall','serious_recall','latency_ms']
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in ablation_rows: w.writerow(r)

    save_plots(args.artifacts / 'plots', results, histories, ablation_rows)
    print('Saved artifacts to', args.artifacts)
    print('Master comparison:')
    for name in BASELINE_IDS + [PROPOSED_ID, 'majority']:
        m=results[name]; print(f"  {name:20s} acc={m['accuracy']:.3f} macroF1={m['macro_f1']:.3f} fatalR={m['per_class']['Fatal injury']['recall']:.3f} seriousR={m['per_class']['Serious Injury']['recall']:.3f}")


def make_model_loaded(model_id, vocab_sizes, numeric_dim, artifacts):
    sd = torch.load(Path(artifacts)/f'{model_id}.pt', map_location='cpu', weights_only=True)
    model = make_model(model_id, sd['vocab_sizes'], len(CLASSES), numeric_dim=sd.get('numeric_dim', numeric_dim))
    model.load_state_dict(sd['state_dict'])
    model.eval()
    return model


if __name__ == '__main__':
    main()


