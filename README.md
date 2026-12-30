# SC-SAFS: Shortcut-Constrained Stability-Aware Feature Selection for Lightweight Cross-Dataset Network Intrusion Detection

Code, raw experimental outputs, and supplementary tables accompanying the manuscript:

> *SC-SAFS: Shortcut-Constrained Stability-Aware Feature Selection for Lightweight Cross-Dataset Network Intrusion Detection*

*(Do not upload the unpublished manuscript `.docx` to this public repository prior to publication/camera-ready approval.)*

## Repository Structure

```text
sc-safs-nids/
├── README.md                          # Overview, dataset instructions, and file descriptions
├── LICENSE                            # MIT License
├── requirements.txt                   # Unpinned Python packages used by the script
├── sc_safs_experiment.py              # Self-contained Kaggle CPU experiment script
├── SC_SAFS_Supplementary_Results.pdf  # Complete Tables S1–S5 and Section S6 specs
└── results/
    ├── results_summary.json           # Machine-readable summary metrics and audits
    ├── lodo_all_runs.csv              # All 384 runs (4 folds × 3 seeds × 8 selectors × 4 models)
    ├── summary_selector_model.csv     # Mean metrics for all 32 selector–model pairs
    ├── per_domain_xgb.csv             # Per-domain XGBoost summary
    ├── feature_diagnostics.csv        # Per-fold R(j), C(j), D(j), and Ψ(j) for 40 features
    ├── feature_scores_mean.csv        # Mean R(j), C(j), D(j), and Ψ(j) across folds
    ├── domain_separability_auc.csv    # Held-out source-RF macro-OvR domain AUC audit
    ├── k_sweep_xgb.csv                # Feature-budget sweep k ∈ {8, 12, 16, 20} (XGBoost, 3 seeds)
    ├── weight_sensitivity.csv         # Weight sensitivity (α, β, γ) (XGBoost, seed 42)
    └── figures/                       # Raw 300-DPI PNG outputs from sc_safs_experiment.py
        ├── fig2_selector_comparison.png
        ├── fig3_radar_profile.png
        ├── fig4_k_budget_curve.png
        ├── fig5_confusion_matrix.png
        ├── fig6_leakage_vs_relevance.png
        └── fig7_leakage_and_stability.png
```

> **Note on figure filenames:** Images inside `results/figures/` keep the original filenames emitted by `sc_safs_experiment.py` (unmodified raw outputs). The manuscript reformats and renumbers figures to fit two-column IEEE layout.

## Dataset

This study uses the publicly released **NF-UQ-NIDS-v2** NetFlow dataset (75,987,976 flows, 46 columns; 4 constituent datasets: `NF-BoT-IoT-v2`, `NF-CSE-CIC-IDS2018-v2`, `NF-ToN-IoT-v2`, `NF-UNSW-NB15-v2`):

- Kaggle dataset slug: `aryashah2k/nfuqnidsv2-network-intrusion-detection-dataset`
- Primary citation: M. Sarhan, S. Layeghy, and M. Portmann, "Towards a standard feature set for NIDS datasets," *Mobile Netw. Appl.*, vol. 27, pp. 357–370, 2022, doi: `10.1007/s11036-021-01843-0`.

The raw CSV is **not** redistributed in this repository due to size and third-party hosting terms.

## Reproducing the Experiment

The archived results were generated on **Kaggle CPU** (total runtime: `1175.71 s`). Exact Kaggle CPU model and library versions were not auto-logged during the run, so `requirements.txt` lists unpinned package names.

### On Kaggle (recommended, matches original run)
1. Create a new Kaggle Notebook (CPU, no GPU required).
2. Add the input dataset `aryashah2k/nfuqnidsv2-network-intrusion-detection-dataset`.
3. Paste and run `sc_safs_experiment.py` in a single code cell.
4. Download `/kaggle/working/sc_safs_results.zip`.

### Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download `NF-UQ-NIDS-v2.csv` and update `DATA_PATH` in `sc_safs_experiment.py`.
3. Run:
   ```bash
   python sc_safs_experiment.py
   ```
   Outputs are written to `sc_safs_outputs/` and archived into `sc_safs_results.zip`.

## Key Protocol Parameters

- **Sampling:** Single uniform random-key reservoir scan (`seed=42`, `500,000`-row chunks), capped at `30,000` flows per `(domain, binary class)` stratum (`60,000` flows/domain, `240,000` unique flows total).
- **LODO Seeds:** `[42, 123, 2026]` (`30,000` stratified training rows redrawn per source domain; held-out target `60,000`-row pool reused across seeds).
- **Headline SC-SAFS Settings:** `k = 12`, `α = 0.50`, `β = 0.25`, `γ = 0.25`, redundancy penalty `δ = 0.15`.
- **Supplementary Tables:** See `SC_SAFS_Supplementary_Results.pdf` for complete 32-configuration results (Table S1), per-domain Logistic Regression ablation (Table S2), full 32-configuration per-domain matrix (Table S3), exploratory paired Wilcoxon + Holm–Bonferroni tests (Table S4), Bayes prevalence-adjusted precision (Table S5), and reproducibility specifications (Section S6).

## Ethics & Data Usage

This project analyzes anonymized/synthetic records from a publicly released benchmark dataset with no personally identifiable user data collected by the authors. No institutional ethics review waiver was formally obtained or claimed.
