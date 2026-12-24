# Dokumentasi Random State (`SEED = 42`)

Seluruh proses stokastik di repositori **`IF2116-ML-Project-A15`** dikunci pada satu seed global `SEED = 42` (didefinisikan di `src/data_preprocessing.py`):

| Komponen | Seed yang Digunakan | Lokasi |
| :--- | :--- | :--- |
| `StratifiedGroupKFold(n_splits=3, shuffle=True)` | `42` | `src/data_preprocessing.py` (`get_cv_folds`) |
| Generator *Evasion* Validation (`light` / `medium`) | `42 + 101 = 143` / `42 + 202 = 244` | `src/data_preprocessing.py` (`build_evasion_dataset`) |
| Generator *Evasion* Test (`light` / `medium`) | `1042 + 101 = 1143` / `1042 + 202 = 1244` | `notebooks/03_preprocessing.ipynb` |
| `LGBMClassifier` (`random_state`) | `42` | `src/models.py` & `notebooks/07_hyperparameter_tuning.ipynb` |
| `Optuna TPESampler` (`ComplementNB` & `LightGBM`) | `42` | `notebooks/07_hyperparameter_tuning.ipynb` |
| `LogisticRegression` (kalibrasi Sigmoid OOF) | `42` | `src/models.py` (`OOFCalibratedModel`) |
| Sampling sub-fold *Learning Curve* | `42` | `notebooks/08_model_comparison.ipynb` |
| `StratifiedShuffleSplit` (sampel 2.000 SMS *global TreeSHAP*) | `42` | `notebooks/09_final_model_evaluation.ipynb` |
| *Group & Lexical Permutation Importance* | `42` | `src/evaluation.py` & `notebooks/09_final_model_evaluation.ipynb` |

*Catatan: perbedaan kecil pada digit desimal ke-5/ke-6 dapat terjadi antarperangkat keras/versi BLAS atau multi-threading CPU.*
