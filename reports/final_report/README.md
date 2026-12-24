# A15 · Peta bukti laporan akhir

[Repository UAS](https://github.com/noitsume/Machine-Learning-A15_Spam-Pesan) · [Alur presentasi lima menit](../../docs/project_overview.md)

Panduan ini menghubungkan 13 bagian laporan dengan bukti yang dihasilkan eksperimen. Naskah PDF 10–15 halaman di luar lampiran belum disertakan. Pertahankan Project ID A15, cantumkan tautan GitHub dan beri nomor, judul serta penjelasan pada setiap tabel dan grafik.

| Bagian yang diminta | Bukti yang digunakan |
| --- | --- |
| 1. Project Identity | [Identitas, kelas, anggota, NIM dan dataset](../../README.md) |
| 2. Problem Formulation | [Masalah utama dan tiga pertanyaan penelitian](../../docs/problem_formulation.md) |
| 3. Dataset and Data Understanding | [Data dan Gambar 1](../../docs/dataset_description.md), [EDA train](../../results/tables/02_eda_train.csv) |
| 4. Preprocessing and Feature Engineering | [Pembersihan dan pasangan](../../src/data_preprocessing.py), [TF-IDF dan ciri gaya](../../src/feature_engineering.py) |
| 5. Experimental Design | [Pemisahan data](../../results/tables/03_split.csv), [baseline](../../experiments/baseline/validation_metrics.csv), [metrik](../../docs/problem_formulation.md) |
| 6. Model Development and Tuning | [F0–F2](../../experiments/feature_experiments/ablation.csv) dan [skor 12 pelatihan](../../experiments/hyperparameter_tuning/fold_scores.csv) |
| 7. Model Comparison and Selection | [Pemilihan fitur](../../experiments/feature_experiments/feature_ranking.csv) dan [keputusan validasi](../../experiments/model_comparison/ranking.csv) |
| 8. Final Model Evaluation | [Hasil test](../../results/evaluation/test_metrics.csv), [Gambar 2](../../results/figures/02_robustness.png) dan [Gambar 3](../../results/figures/03_confusion.png) |
| 9. Model Interpretation | [Tiga pengacakan per blok fitur](../../results/tables/permutation.csv) |
| 10. Error and Limitation Analysis | [FP dan FN per ID](../../results/error_analysis/test_errors.csv), [keterbatasan dan contoh](../../docs/project_overview.md) |
| 11. Reproducibility | [Cara menjalankan](../../reproducibility/run_instructions.md), [versi](../../requirements.txt), [seed](../../reproducibility/random_state.md) |
| 12. Conclusion | [Jawaban berdasarkan hasil dan batas cakupan](../../docs/project_overview.md) |
| 13. References | [Daftar referensi](../../docs/references.md) |

Folder M2 sampai M7 disediakan untuk laporan milestone asli kelompok. Artefak evaluasi yang dihasilkan notebook berada di `results/`.
