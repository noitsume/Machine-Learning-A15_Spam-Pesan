# A15 · Peta bukti laporan akhir

[Repository UAS](https://github.com/noitsume/Machine-Learning-A15_Spam-Pesan) · [Demo HTML offline](demo.html) · [Alur presentasi lima menit](../../docs/project_overview.md)

[Buka laporan UAS IF2116 A15](Laporan_UAS_IF2116_A15.pdf) · [Panduan menjawab pertanyaan tentang sisipan titik](../../results/evaluation/dot_diagnostics/README.md)

Laporan memuat satu sampul dan 14 halaman isi. Nomor halaman berikut mengacu pada angka di bagian bawah halaman. Lihat halaman 7–8 untuk hasil evaluasi, 9–11 untuk penelusuran perubahan keputusan, dan 12 untuk contoh kegagalan serta keterbatasan.

**Tabel 1. Peta bukti untuk 13 bagian laporan.** Tautan mengarah ke data, kode atau penjelasan yang mendasari setiap bagian.

| Bagian yang diminta | Bukti dari eksperimen |
| --- | --- |
| 1. Project Identity | [Identitas, anggota, NIM dan dataset](../../README.md) |
| 2. Problem Formulation | [Tujuan dan tiga pertanyaan utama](../../docs/problem_formulation.md) |
| 3. Dataset and Data Understanding | [Sumber, distribusi dan Gambar 1](../../docs/dataset_description.md) |
| 4. Preprocessing and Feature Engineering | [Karantina](../../src/data_preprocessing.py), [TF-IDF dan fitur leksikal](../../src/feature_engineering.py) |
| 5. Experimental Design | [Pembagian](../../results/tables/03_split.csv), [baseline LinearSVC](../../notebooks/04_baseline_model.ipynb) dan [aturan evaluasi](../../docs/problem_formulation.md) |
| 6. Model Development and Tuning | [F0–F2](../../experiments/feature_experiments/ablation.csv) dan [27 pelatihan tuning](../../experiments/hyperparameter_tuning/fold_scores.csv) |
| 7. Model Comparison and Selection | [Fitur terpilih](../../experiments/feature_experiments/feature_ranking.csv) dan [peringkat validasi asli](../../experiments/model_comparison/ranking.csv) |
| 8. Final Model Evaluation | [Test asli](../../results/evaluation/original_metrics.csv), [subset](../../results/evaluation/natural_subsets.csv), [tantangan](../../results/evaluation/stress_mean.csv), [Gambar 2](../../results/figures/02_original.png) dan [Gambar 3](../../results/figures/03_stress.png) |
| 9. Model Interpretation | [Pengacakan blok fitur pada test asli](../../results/tables/permutation.csv), [uji sisipan titik dan jejak keputusan](../../results/evaluation/dot_diagnostics/README.md) |
| 10. Error and Limitation Analysis | [Kesalahan per ID](../../results/error_analysis/original_errors.csv), [perbandingan berpasangan](../../results/evaluation/paired_comparison.csv) dan [batas interpretasi](../../docs/project_overview.md) |
| 11. Reproducibility | [Cara menjalankan](../../reproducibility/run_instructions.md), [versi](../../requirements.txt) dan [seed](../../reproducibility/random_state.md) |
| 12. Conclusion | [Kesimpulan dan jawaban untuk presentasi](../../docs/project_overview.md) |
| 13. References | [Referensi](../../docs/references.md) |

Folder M2 sampai M7 disediakan untuk laporan milestone kelompok.
