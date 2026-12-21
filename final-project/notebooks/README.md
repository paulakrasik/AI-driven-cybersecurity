# Notebooks

This directory stores reproducible interactive demonstration notebooks for the project.

- **[`01_end_to_end_demo.ipynb`](01_end_to_end_demo.ipynb)** *(Implemented & executed in M5)* — Unified end-to-end walkthrough covering:
  1. Frozen base splits (`seed=42`) & independent post-tuning holdout (`seed=2027`) leakage audit.
  2. Four-model comparison (Rule Baseline, Isolation Forest, Autoencoder, Random Forest) and overfitting audit.
  3. Calibration-only OOD False Positive mitigation (Split-Conformal UCB, Subgroup-Aware, Hybrid RF+AE) & probability calibration (`Brier`/`ECE`).
  4. Three-round isolated adversarial arms race & easy-vs-hard-to-spoof feature analysis.
  5. Exact TreeSHAP + Autoencoder MSE explanations across TP, TN, FP, and FN cases + governed Meta-AI human oversight log.
  6. Controlled error-handling verification.

## Re-executing the Notebook

From `final-project/`:

```bash
.venv/Scripts/jupyter-nbconvert.exe --to notebook --execute --inplace notebooks/01_end_to_end_demo.ipynb
```

For the command-line pipelines, run `python -m src.run_baseline`, `python -m src.run_m4_ai_integration`, and `python -m src.run_m5_end_to_end`.
