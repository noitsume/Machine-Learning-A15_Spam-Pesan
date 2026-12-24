# Project Overview — IF2116-ML-Project-A15

## Identitas Proyek
| Keterangan | Isi |
| :--- | :--- |
| **Project ID** | `A15` *(sama dengan M1–M6)* |
| **Nama Proyek** | Klasifikasi Biner SMS Spam & Evaluasi Ketahanan *Evasion* (*Leetspeak*) |
| **Mata Kuliah** | IF2116 — Pembelajaran Mesin |
| **Kelas** | IF A Pagi |
| **Program Studi** | S-1 Teknik Informatika, Universitas Mikroskil |
| **Tahap** | Final Project UAS (lanjutan dari UTS Milestone 1) |

## Anggota Kelompok A15
| Nama Anggota | NIM |
| :--- | :--- |
| Julian Caesar Eben Ezer Simorangkir | `231111575` |
| Howard Farrel Hura | `231111644` |
| Kevin Luther Kiyosaki Gultom | `231111131` |

## Perubahan dari UTS ke UAS

[Versi UTS yang menjadi acuan](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan/tree/82140d9be62bc1b7c1f44ba8377bb7978d169b07) menggunakan 66.288 SMS bersih. Kedua berkas sumber dan [pembagian akhir UTS](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan/blob/82140d9be62bc1b7c1f44ba8377bb7978d169b07/hasil/preprocessing/pembagian_data.csv) memiliki SHA-256 yang sama dengan berkas yang digunakan di UAS. Sebanyak 46.301 SMS dipakai untuk melatih model, 9.955 untuk memilih konfigurasi dan 10.032 untuk menguji model yang sudah dipilih.

| Tahap | UTS | UAS |
| --- | --- | --- |
| Perbandingan model | Logistic Regression memakai TF-IDF kata. Linear SVM sekaligus menambah fitur karakter. | [Notebook 05](../notebooks/05_candidate_models.ipynb) membandingkan ComplementNB dan LightGBM dengan 30.000 fitur kata dan 50.000 fitur karakter yang sama. |
| Ejaan samaran | [Tujuh contoh manual](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan/blob/82140d9be62bc1b7c1f44ba8377bb7978d169b07/hasil/prediksi_sendiri/prediksi_input_sendiri.csv). Salah satunya berubah dari spam menjadi ham saat kata `Discount` dan dua kata lain disamarkan. | [Notebook 06](../notebooks/06_advanced_experiments.ipynb) memisahkan dampak normalisasi ejaan dan sepuluh fitur leksikal. Setiap pesan validasi memiliki versi asli, samaran ringan dan samaran sedang. |
| Pemilihan | [Macro-F1 validasi](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan/blob/82140d9be62bc1b7c1f44ba8377bb7978d169b07/hasil/evaluasi/hasil_validasi.csv) sebesar 0,9798 untuk Logistic Regression dan 0,9897 untuk SVM. | [Notebook 07](../notebooks/07_hyperparameter_tuning.ipynb) menilai konfigurasi di tiga fold data latih. [Notebook 08](../notebooks/08_model_comparison.ipynb) menguji kalibrasi dan memilih model dengan biaya validasi terendah di antara dua kandidat baru. |
| Evaluasi | Test disisihkan. | [Notebook 09](../notebooks/09_final_model_evaluation.ipynb) mengevaluasi keputusan terkunci, menjelaskan kontribusi fitur dengan TreeSHAP, mengacak kelompok fitur untuk mengukur dampaknya, lalu mengelompokkan kesalahan. |

### Membandingkan pada SMS validasi yang sama

Salah blokir berarti SMS biasa diprediksi sebagai spam (FP). Spam lolos berarti spam diprediksi sebagai SMS biasa (FN). Kami menghitung total biaya dengan rumus `3 × FP + FN`. Bobot itu merupakan asumsi proyek tentang dampak kesalahan. Biaya SVM di bawah dihitung kembali dari prediksi UTS dengan rumus UAS.

| Konfigurasi pada 9.955 SMS validasi | Macro-F1 | Salah blokir | Spam lolos | Total biaya |
| --- | ---: | ---: | ---: | ---: |
| Linear SVM UTS | 0,9897 | 29 | 69 | 156 |
| LightGBM UAS dengan sigmoid, ambang 0,50 | 0,9916 | 39 | 41 | 158 |
| LightGBM UAS dengan sigmoid, ambang 0,62 | 0,9921 | 27 | 48 | 129 |
| **LightGBM UAS dengan sigmoid, ambang 0,82** | **0,9903** | **16** | **76** | **124** |

Sumber perhitungan adalah [prediksi UTS](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan/blob/82140d9be62bc1b7c1f44ba8377bb7978d169b07/hasil/evaluasi/prediksi_validasi.csv) dan [91 ambang per kandidat UAS](../experiments/model_comparison/threshold_cost_sweep.csv). Skor UTS di notebook UAS merupakan referensi historis. SVM memakai tanda skor keputusan di UTS.

Pada validasi, ambang 0,62 memberi Macro-F1 tertinggi untuk LightGBM. Ambang 0,82 dan 0,83 sama-sama memberi biaya minimum. Notebook 08 memakai `idxmin()` pada daftar ambang berurutan sehingga memilih 0,82. Dibanding SVM, pilihan ini mengurangi salah blokir sebanyak 13 pesan, dengan tambahan 7 spam yang lolos. Biaya turun 32 satuan, atau 20,5%.

### Apa yang diperbaiki oleh normalisasi

Pada [uji samaran sedang di validasi](../experiments/feature_experiments/ablation_feature_engineering.csv), dari 3.906 spam, ada 163 yang dikenali LightGBM dasar (F0) pada teks asli tetapi lolos setelah disamarkan. Dengan normalisasi saja (F2), jumlah yang berubah seperti itu turun menjadi 1. Untuk F3, angkanya 0, tetapi 112 dari 6.049 SMS biasa berubah dari benar menjadi salah blokir. Angka ini mengukur perubahan keputusan pada pasangan pesan. Kesalahan yang sudah terjadi pada pesan asli tidak ikut dihitung.

Pada [contoh diskon 40%](../results/tables/xai_counterfactual_manual.csv), model akhir menganggap versi asli dan versi samaran sama-sama ham. Prediksinya konsisten, tetapi contoh ini sendiri tidak membuktikan keberhasilan mendeteksi promosi. Bukti ketahanan berasal dari pengujian berpasangan pada seluruh split.

### Batas interpretasi hasil akhir

[Model terkunci](../models/model_config.json) memakai F3, yang menggabungkan normalisasi ejaan untuk TF-IDF dan sepuluh ciri leksikal dari teks asli. Pada 10.032 SMS uji, Macro-F1 sebesar [0,9934 pada teks asli](../results/evaluation/final_test_metrics.csv) dan [0,9913 pada samaran sedang](../results/evaluation/final_test_evasion_metrics.csv). Dari [52 spam yang lolos](../results/error_analysis/error_pattern_summary.csv), 37 masuk kategori tanpa URL atau simbol promosi. Pengujian ini belum mengukur ketahanan terhadap parafrasa atau SMS Indonesia terbaru.
