# Machine Learning-A15_Spam Pesan

**IF2116 · Proyek UAS A15 · Klasifikasi spam SMS**

Kelompok A15 menguji apakah penyaring spam tetap mengenali pesan saat sebagian huruf diganti angka, misalnya `Discount` menjadi `D1scount`. Kami juga mengukur dampak salah memblokir SMS biasa (*ham*) dan meloloskan spam.

Model akhir **LightGBM dengan kalibrasi sigmoid dan ambang 0,82** salah memblokir **10 dari 6.187** SMS biasa dan meloloskan **52 dari 3.845** spam pada data uji. Pada ambang 0,50 angkanya masing-masing 26 dan 32. Pilihan ambang dibuat dari data validasi dengan bobot biaya 3 untuk salah blokir dan 1 untuk spam yang lolos.

[Perubahan dari UTS](docs/project_overview.md) · [Jalankan atau verifikasi model](reproducibility/run_instructions.md) · [Hasil uji](results/evaluation/final_test_metrics.csv) · [Peta laporan](reports/final_report/README.md)

## Identitas Proyek

| Keterangan | Isi |
| :--- | :--- |
| **Project ID** | **`A15`** *(konsisten dengan M1–M6)* |
| **Kelas** | IF A Pagi |
| **Mata Kuliah** | IF2116 — Pembelajaran Mesin |
| **Program Studi** | S-1 Teknik Informatika, Universitas Mikroskil |
| **Dataset** | [Super SMS Dataset](https://github.com/smspamresearch/spstudy) (Salman, Ikram, & Kaafar, IEEE Access 2024, DOI `10.1109/ACCESS.2024.3364671`) |
| **Repository UAS** | [Machine Learning-A15_Spam Pesan](https://github.com/noitsume/Machine-Learning-A15_Spam-Pesan) |
| **Repository UTS (M1)** | [github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan) |

| Anggota Kelompok A15 | NIM |
| :--- | :--- |
| Julian Caesar Eben Ezer Simorangkir | `231111575` |
| Howard Farrel Hura | `231111644` |
| Kevin Luther Kiyosaki Gultom | `231111131` |

---

## Ringkasan Dataset & Anti-Leakage

- **SHA-256 `data/raw/super_sms_dataset.csv`:** `ba825b468b59fb229cc56c15a6c2d14d593a88051d54ea2f402166bf2ab894d3`
- **Data mentah:** `67.010` baris (`40.830` Ham, `26.178` Spam, `2` label kosong/tidak valid).
- **Pembersihan awal:** `116` baris disisihkan (`66.894` lolos).
- **Isolasi pola lintas split (`kunci_kelompok()`):** `606` baris dikarantina.
- **Split akhir (identik 100% dengan UTS Milestone 1):**
  - **`train`:** `46.301` SMS (`28.181` Ham / `18.120` Spam, `39,14%` Spam)
  - **`validation`:** `9.955` SMS (`6.049` Ham / `3.906` Spam, `39,24%` Spam)
  - **`test`:** `10.032` SMS (`6.187` Ham / `3.845` Spam, `38,33%` Spam) — **hanya dievaluasi 1× di `09_final_model_evaluation.ipynb`**
- **Temuan EDA Train (`02_eda.ipynb`):**
  - URL: **22,19%** pada Spam vs **0,04%** pada Ham.
  - Token campur huruf-angka (*alnum mixed*): **24,35%** pada Spam vs **5,40%** pada Ham.
  - Simbol mata uang/`%`: **2,73%** pada Spam vs **0,46%** pada Ham.
  - Median panjang SMS: **134 karakter** (Spam) vs **50 karakter** (Ham).

---

## Ringkasan Hasil Eksperimen Aktual

### 1. Baseline, referensi UTS dan kandidat pada 9.955 SMS validasi
Dua baris terakhir membandingkan kandidat baru dengan fitur TF-IDF yang sama. Angka waktu latih merujuk ke [eksperimen awal](experiments/candidate_models/hasil_kandidat_awal.csv) dan [baseline](experiments/baseline/hasil_baseline.csv) pada mesin kelompok.

| Model | Peran | CV Macro-F1 (mean ± std) | Val Macro-F1 | Val Accuracy | PR-AUC | Brier | FP Rate Ham | Waktu latih (detik) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DummyClassifier` (Most Frequent) | Sanity baseline | `0,3784 ± 0,0012` | `0,3780` | `0,6076` | `0,3924` | `0,3924` | `0,00%` | `0,00` |
| `ComplementNB` (kata 1–2 saja) | Baseline teks baru | `0,9758 ± 0,0005` | `0,9736` | `0,9748` | `0,9936` | `0,0204` | `2,28%` | `2,44` |
| *UTS Ref: Logistic Regression (kata)* | *Referensi M1* | *`0,9820 ± 0,0013`* | *`0,9798`* | *`0,9808`* | *—* | *—* | *`0,88%`* | *`1,88`* |
| *UTS Ref: Linear SVM (kata+karakter)* | *Referensi M1* | *`0,9909 ± 0,0014`* | *`0,9897`* | *`0,9902`* | *—* | *—* | *`0,48%`* | *`9,82`* |
| **`ComplementNB` (kata+karakter)** | **Kandidat Baru 1** | `0,9770 ± 0,0004` | `0,9747` | `0,9758` | `0,9939` | `0,0203` | `2,56%` | `13,17` |
| **`LightGBM` (kata+karakter)** | **Kandidat Baru 2** | **`0,9902 ± 0,0002`** | **`0,9903`** | **`0,9908`** | **`0,9983`** | **`0,0081`** | **`0,55%`** | `102,59` |

### 2. Studi *Ablation* Feature Engineering & Uji *Evasion* (Validation `9.955` SMS)
Sumber: `experiments/feature_experiments/ablation_feature_engineering.csv`.

| Model | Konfigurasi Fitur | Clean Macro-F1 | Medium Evasion Macro-F1 | Flip Spam→Ham (Med) | Flip Ham→Spam (Med) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `ComplementNB` | `F0`: TF-IDF dasar | `0,9747` | `0,9677` | `0,69%` | `1,45%` |
| `ComplementNB` | `F1`: TF-IDF + Leksikal | `0,9750` | `0,9648` | `0,38%` | `2,08%` |
| `ComplementNB` | `F2`: Norm Leetspeak + TF-IDF | `0,9746` | **`0,9746`** | **`0,00%`** | **`0,00%`** |
| `ComplementNB` | `F3`: Norm + TF-IDF + Leksikal | `0,9751` | `0,9731` | **`0,00%`** | `0,51%` |
| `LightGBM` | `F0`: TF-IDF dasar | `0,9903` | `0,9751` | **`4,17%`** | `0,02%` |
| `LightGBM` | `F1`: TF-IDF + Leksikal | **`0,9920`** | `0,9855` | `0,38%` | `1,09%` |
| `LightGBM` | `F2`: Norm Leetspeak + TF-IDF | `0,9898` | **`0,9897`** | `0,03%` | **`0,00%`** |
| `LightGBM` | `F3`: Norm + TF-IDF + Leksikal | `0,9919` | `0,9823` | **`0,00%`** | `1,85%` |

> **Dampak normalisasi.** Normalisasi *leetspeak* terjaga (`F2`) memangkas *Flip Rate Spam→Ham* pada `LightGBM` dari **`4,17%` → `0,03%`**. Fitur `alnum_mixed_count` pada `F3` menaikkan skor *Clean* (`0,9919`) dan menekan `Spam→Ham` ke **`0,00%`**, tetapi sedikit menaikkan `Ham→Spam` (`1,85%`) ketika SMS Ham ikut disamarkan — sebuah *trade-off* nyata yang dibahas jujur di laporan.

### 3. Pencarian parameter, kalibrasi dan pemilihan model pada validasi
Kami menilai [hiperparameter](experiments/hyperparameter_tuning/best_hyperparameters.json) pada tiga fold data latih, lalu membandingkan [hasil kalibrasi dan biaya](experiments/model_comparison/model_comparison_summary.csv) pada validasi. Pengaturan [Optuna](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html) menggunakan sampel acak hingga percobaan ke-10 dalam setiap studi.

- **Optuna `ComplementNB` (10 acak dan 10 TPE):** CV Macro-F1 mencapai `0,9818` (`alpha=0,0165`, `norm=True`). Kalibrasi **Isotonic OOF** menurunkan Brier Score dari `0,2500 → 0,0158`.
- **Optuna `LightGBM` (8 percobaan acak):** CV Macro-F1 **`0,9915 ± 0,0001`** (`n_estimators=200`, `learning_rate=0,1847`, `num_leaves=50`, `min_child_samples=42`, `colsample_bytree=0,1968`, `reg_alpha=0,0038`, `reg_lambda=0,0016`). Kalibrasi **Sigmoid OOF** menurunkan Brier Score dari `0,0066 → 0,0063`.
- **Model Final Terpilih (berdasarkan *Expected Cost* minimum `FP Ham = 3, FN Spam = 1`):**
  **`LightGBM Tuned (F3 + Sigmoid)` @ Threshold `0,82`** — Expected Cost Val **`0,0125`** (vs `ComplementNB Tuned`: `0,0260`), Val Macro-F1 **`0,9903`**, PR-AUC **`0,9987`**, FP Rate Ham **`0,26%`**.

Pada [tabel ambang](experiments/model_comparison/threshold_cost_sweep.csv), LightGBM mencapai biaya validasi minimum yang sama pada 0,82 dan 0,83. Kode memilih nilai pertama, 0,82. Dengan 16 salah blokir dan 76 spam lolos, biaya rata-ratanya (3 × 16 + 76) / 9.955 = 0,01246.

### 4. Evaluasi Final 1× pada `10.032` SMS *Test Set* (`09_final_model_evaluation.ipynb`)
Sumber: `results/evaluation/final_test_metrics.csv` & `final_test_evasion_metrics.csv`.

| Skenario Test (`10.032` SMS) | Threshold | Macro-F1 | Accuracy | Precision Spam | Recall Spam | PR-AUC | ROC-AUC | Brier | FP Ham / FN Spam (FP Rate) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean Test (Default)** | `0,50` | `0,9939` | `0,9942` | `0,9932` | `0,9917` | `0,9995` | `0,9996` | `0,0045` | `26 / 32` (`0,42%`) |
| **Clean Test (Terkunci)** | **`0,82`** | **`0,9934`** | **`0,9938`** | **`0,9974`** | **`0,9865`** | **`0,9995`** | **`0,9996`** | **`0,0045`** | **`10 / 52` (`0,16%`)** |
| **Light Evasion Test** | `0,82` | `0,9927` | — | — | `0,9873` | — | — | — | Flip S→H `0,29%` · H→S `0,16%` |
| **Medium Evasion Test** | `0,82` | `0,9913` | `0,9917` | — | `0,9925` | — | — | — | Flip S→H **`0,05%`** · H→S `0,71%` |

### 5. Temuan Utama Explainable AI (XAI) & Error Analysis
- **Exact TreeSHAP (`pred_contrib=True`):** terverifikasi *Local Accuracy* (`max |recon - raw_margin| = 9,47 × 10⁻⁶`). Fitur global teratas: `len_char` (`2,11`), `upper_ratio` (`1,89`), `quest_count` (`0,73`), `len_word` (`0,59`), dan n-gram karakter URL/pola (`ttp`, `htt`, ` http`, ` xx`, ` rs`).
- **Group Permutation Importance (Test):** kelompok **`karakter`** (`ΔF1 = 0,3980`) dan **`leksikal`** (`ΔF1 = 0,0552`, hanya 10 fitur!) menjadi penopang utama, jauh melampaui `kata` (`ΔF1 = 0,0007`).
- **Error Analysis (`62` kesalahan dari `10.032` SMS test: `FP = 10`, `FN = 52`):** `71,15%` FN adalah *spam tanpa URL/simbol promo*, `17,31%` FN *spam dengan ejaan/kode tak lazim*; `60,00%` FP adalah *ham bergaya ambigu lainnya*, dan `20,00%` FP *ham yang memuat URL/simbol promo*.

---

## Struktur Repositori (Sesuai Standar IF2116)

```text
Machine-Learning-A15_Spam-Pesan/
├── README.md
├── requirements.txt
├── .gitignore
├── .gitattributes
├── docs/                   # project_overview, problem_formulation, dataset_description, references
├── data/
│   ├── README.md
│   ├── raw/                # super_sms_dataset.csv & pembagian_awal.csv (utuh, SHA-256 terkunci)
│   ├── processed/          # hasil preprocessing, manifest split identik UTS, pasangan evasion
│   └── external/           # catatan referensi angka UTS Milestone 1
├── notebooks/              # 01_data_understanding.ipynb s.d. 09_final_model_evaluation.ipynb
├── src/                    # data_preprocessing, feature_engineering, feature_selection, models, evaluation, visualization
├── experiments/            # baseline, candidate_models, feature_experiments, hyperparameter_tuning, model_comparison
├── results/                # figures (fig01–fig18), tables, evaluation, error_analysis
├── models/                 # final_model/final_model.joblib (1.89 MB) & model_config.json
├── reports/                # M2–M7 & final_report/README.md (pemetaan 13 bagian PDF)
└── reproducibility/        # environment.txt, random_state.md, experiment_config.json, run_instructions.md
```

---

## Menjalankan proyek

Ikuti [panduan eksekusi](reproducibility/run_instructions.md) untuk memeriksa 10.032 prediksi dengan model tersimpan atau melatih ulang melalui notebook 01–09. Versi pustaka tercantum dalam [requirements.txt](requirements.txt).

[Grafik hasil eksperimen](results/figures/) dan [tabel](results/tables/) tersedia secara terpisah. [Peta laporan akhir](reports/final_report/README.md) menghubungkan 13 bagian laporan dengan notebook, tabel, dan grafik pendukung.
