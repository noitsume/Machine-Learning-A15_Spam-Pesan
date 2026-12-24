# Panduan Pemetaan 13 Bagian Laporan Final PDF (`reports/final_report/`)

Gunakan pemetaan ini saat menyusun laporan PDF **10–15 halaman** (di luar lampiran). **Seluruh angka, tabel, dan grafik diambil langsung dari keluaran eksperimen di repository ini.**

| No | Bagian Wajib Laporan | Sumber Notebook / CSV / Gambar |
| :-: | :--- | :--- |
| **1** | **Project Identity** | `README.md`, `docs/project_overview.md` (`Project ID: A15`, link GitHub) |
| **2** | **Problem Formulation** | `docs/problem_formulation.md` (RQ1, RQ2, RQ3, konteks *evasion* & *cost-sensitive*) |
| **3** | **Dataset and Data Understanding** | `notebooks/01_data_understanding.ipynb`, `02_eda.ipynb`, `results/tables/01_data_understanding_summary.csv`, `02_eda_statistik_train.csv`, **`fig01`**, **`fig02`**, **`fig03`** |
| **4** | **Preprocessing and Feature Engineering** | `notebooks/03_preprocessing.ipynb`, `06_advanced_experiments.ipynb`, `results/tables/03_split_summary.csv`, `experiments/feature_experiments/ablation_feature_engineering.csv`, `feature_selection_chi2.csv`, **`fig04`**, **`fig05`**, **`fig06`** |
| **5** | **Experimental Design** | `notebooks/04_baseline_model.ipynb`, `05_candidate_models.ipynb`, `experiments/baseline/hasil_baseline.csv`, `experiments/candidate_models/hasil_kandidat_awal.csv` |
| **6** | **Model Development and Tuning** | `notebooks/07_hyperparameter_tuning.ipynb`, `experiments/hyperparameter_tuning/optuna_complementnb_trials.csv`, `optuna_lightgbm_trials.csv`, `best_hyperparameters.json`, **`fig07`** |
| **7** | **Model Comparison and Selection** | `notebooks/08_model_comparison.ipynb`, `results/tables/tabel_perbandingan_model.csv`, `experiments/model_comparison/calibration_comparison.csv`, `threshold_cost_sweep.csv`, **`fig08`**, **`fig09`**, **`fig10`**, **`fig11`** |
| **8** | **Final Model Evaluation** | `notebooks/09_final_model_evaluation.ipynb`, `results/evaluation/final_test_metrics.csv`, `final_test_classification_report.csv`, `final_test_evasion_metrics.csv`, **`fig12`**, **`fig13`** |
| **9** | **Model Interpretation** | `notebooks/09_final_model_evaluation.ipynb`, `results/tables/xai_top_features_global.csv`, `xai_permutation_importance.csv`, `xai_counterfactual_manual.csv`, **`fig14`**, **`fig15`**, **`fig16`**, **`fig17`** |
| **10** | **Error and Limitation Analysis** | `notebooks/09_final_model_evaluation.ipynb`, `results/error_analysis/error_pattern_summary.csv`, `test_errors_fp_fn.csv`, **`fig18`** |
| **11** | **Reproducibility** | `reproducibility/` (`environment.txt`, `random_state.md`, `experiment_config.json`, `run_instructions.md`), `requirements.txt`, tautan GitHub |
| **12** | **Conclusion** | Ringkasan jawaban RQ1–RQ3 berdasarkan temuan aktual |
| **13** | **References** | `docs/references.md` |

> *Simpan file PDF final laporan kelompok kalian di folder `reports/final_report/` sebelum pengumpulan.*
