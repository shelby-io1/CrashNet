# Recent literature and research gap (2024–2026)

This table records the recent work used to frame the Lab 3/4 design. All entries are from 2024–2026. Links are included so the cited claims can be checked directly.

| # | Source | Focus / method | Reported contribution | Gap relevant to this project | How CrashNet addresses it |
|---|--------|----------------|----------------------|------------------------------|---------------------------|
| 1 | Benfaress, I., Bouhoute, A. & Zinedine, A. (2024). *Enhancing Traffic Accident Severity Prediction Using ResNet and SHAP for Interpretability*. **AI**, 5(4), 2568–2585. [DOI](https://doi.org/10.3390/ai5040124) | Residual network for structured traffic-accident data, compared with CNN/LSTM/Darknet/Xception; SHAP for explanation. | Residual learning improved tabular severity prediction; SHAP identified important factors; tested on UK and a 12,316-row India dataset. | The paper excludes post-incident variables but also drops `Time` and gives limited attention to minority-class recall, class imbalance, and a unified ablation study. | Keeps pre-crash time information via engineered `time_sin/time_cos/night/rush` features, excludes outcome fields, uses residual blocks in the proposed model, and reports Fatal/Serious recall plus local perturbation explanations. |
| 2 | Han, W., Zhou, X., Zhang, A., Zhao, L. & Pan, G. (2024). *AE-TabNet: A Two-stage Framework for Traffic Crash Severity Prediction with Imbalanced Data*. **ICIFMA 2024**, 301–306. [DOI](https://doi.org/10.1145/3704558.3704581) | Autoencoder + TabNet two-stage framework for imbalanced crash severity data. | Reported improvement over classical TabNet on imbalanced crash data. | Focuses on one architecture; limited comparison with other deep tabular models and no explicit resource/latency reporting. | Benchmarks TabNet alongside MLP, FT-Transformer, and 1D CNN on the same split; records parameter counts and per-sample latency. |
| 3 | Pei, Y., Wen, Y. & Pan, S. (2025). *Traffic crash severity prediction based on interpretable deep learning model*. **Transportation Letters**, 17(5), 895–909. [DOI](https://doi.org/10.1080/19427867.2024.2398336) | Attention-based interpretable deep model for crash severity. | Weather and road-surface conditions were found to increase fatal risk. | Interpretability is demonstrated, but class-imbalance strategy and ablation of individual architectural components are not the central contribution. | Uses feature-attention gating in the proposed model and removes it in ablation B, so the value of attention is measured directly on the same test set. |
| 4 | Gider, V., Ekinci, S., Izci, D., Gokalp, I., Rashdan, M. & Salman, M. (2026). *Comparative evaluation of XGBoost, TabNet, and FT transformer models for fatal crash prediction under extreme class imbalance*. **Scientific Reports**, 16, 25809. [DOI](https://doi.org/10.1038/s41598-026-55751-y) | XGBoost vs TabNet vs FT-Transformer under <1% fatal crashes; leakage-controlled ex-ante feature selection; training-only SMOTE; ROC-AUC, PR-AUC, Recall@K, calibration, cost analysis. | FT-Transformer led on ROC-AUC (0.820) and PR-AUC (0.031), captured ~44% of fatal crashes in the top 10% risk cases; external benchmark used a 12,316-row crash corpus. | Uses binary fatal/non-fatal framing and SMOTE; does not publish a three-class severity ablation of attention/residual/loss components in one repository. | Uses the original three-class target, class-weighted/focal loss instead of resampling, saves preprocessors/split indices, compares 4 baselines + proposed + 3 ablations, and reports macro-F1, PR-AUC, per-class recall, params, and latency. |
| 5 | Kotsyubynska, Y. et al. (2026). *Machine Learning and Deep Learning for Predicting Traffic Crash Injury Severity: A Systematic Review and Meta-analysis 2014–2025*. **Journal of Road Safety**. [Article](https://journalofroadsafety.org/article/156042-machine-learning-and-deep-learning-for-predicting-traffic-crash-injury-severity-a-systematic-review-and-meta-analysis-2014-2025) | Systematic review/meta-analysis of ML/DL crash injury severity studies. | Concludes ML/DL is effective when evaluation metrics and sample size are appropriate; highlights methodological heterogeneity. | Heterogeneous datasets/metrics make direct comparison difficult; many studies still emphasize accuracy. | Uses one held-out stratified test set, shared `src/metrics.py`, a majority-class reference, and macro-F1 as the primary metric so all models are directly comparable. |

## Consolidated gap statement

Recent work shows that deep tabular models (ResNet-style residual networks, TabNet, FT-Transformer, attention models) can improve crash-severity prediction, and that explainability is important in this safety-critical domain. However, the surveyed studies leave four practical gaps:

1. **Accuracy paradox and minority recall** — highly imbalanced crash data makes accuracy misleading; Fatal and Serious recall must be reported explicitly.
2. **Leakage discipline** — post-crash fields must be excluded and preprocessing must be fitted only on training data; split indices and preprocessors should be saved.
3. **Fair architecture comparison** — baselines and the proposed model must share the exact same data, split, metrics, and evaluation protocol, including parameter count and latency.
4. **Ablation + local explanation** — adding a component is not enough; its contribution must be measured by removing it, and individual predictions need an explanation signal.

CrashNet is designed around those four gaps: leakage-free `src/data_pipeline.py`, shared `src/metrics.py`, four distinct DL baselines, an attentive residual proposed model with focal loss, three ablations (A–D), saved weights/manifest, and a decoupled inference API that returns confidence, latency, and top feature drivers.

## Final results (held-out test set)

Generated with `python -m src.train --epochs 60 --patience 12 --batch-size 256` (seed 42). Full tables: `experiments/lab3_baselines_table.csv`, `experiments/lab4_master_comparison.csv`, `experiments/lab4_ablation_table.csv`, and `artifacts/metrics.json`.

### Master comparison

| Model | Accuracy | Macro F1 | Fatal recall | Serious recall | PR-AUC | Params | Latency/sample |
|-------|---------:|---------:|-------------:|---------------:|-------:|-------:|---------------:|
| MLP | 0.676 | 0.377 | 0.130 | 0.359 | 0.376 | 58,483 | 0.51 ms |
| TabNet | 0.426 | 0.279 | 0.609 | 0.248 | 0.349 | 14,146 | 1.06 ms |
| FT-Transformer | 0.446 | 0.295 | 0.609 | 0.351 | 0.349 | 13,267 | 0.93 ms |
| 1D CNN | 0.560 | 0.321 | 0.478 | 0.202 | 0.360 | 22,451 | 0.65 ms |
| **Proposed** | **0.748** | **0.411** | 0.130 | 0.271 | 0.365 | 303,334 | 0.93 ms |
| Majority reference | 0.846 | 0.305 | 0.000 | 0.000 | 0.333 | — | — |

The proposed model has the best Macro F1 (0.411) and weighted F1 (0.756), beating the best baseline MLP by +0.034 Macro F1 and the majority reference by +0.106 Macro F1. Accuracy remains below the majority reference (0.846), which is expected with 84.6% Slight injuries; accuracy alone would hide zero Fatal/Serious detection. TabNet and FT-Transformer recover more Fatal cases (0.609 recall) but at much lower overall Macro F1, showing the precision/recall trade-off on a class with only 23 test cases.

### Ablation study (A–D)

| Variant | Accuracy | Macro F1 | Fatal recall | Serious recall |
|---------|---------:|---------:|-------------:|---------------:|
| A: Full proposed | 0.748 | **0.411** | 0.130 | 0.271 |
| B: w/o feature attention | 0.731 | 0.360 | 0.043 | 0.218 |
| C: w/o residual connections | 0.745 | 0.363 | 0.043 | 0.206 |
| D: w/o focal loss (weighted CE) | 0.704 | 0.399 | 0.130 | 0.328 |

Removing attention costs 0.051 Macro F1 and removing residual connections costs 0.048, so both architectural enhancements contribute. Replacing focal loss with weighted CE costs 0.012 Macro F1 and 0.044 accuracy, although variant D has higher Serious recall; this is a genuine class-recall/overall-metric trade-off rather than a clear failure.

### Honest limitation

Fatal recall is still low for every model except TabNet/FT-Transformer, which achieve it by over-predicting Fatal and sacrificing precision/overall F1. With only 158 Fatal rows total (23 in test), the primary metric should remain Macro F1 with Fatal/Serious recall reported alongside it. A richer dataset or validated decision-threshold tuning would be needed before deployment-level Fatal detection could be claimed.
