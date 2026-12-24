# Machine Learning-A15_Spam Pesan

**IF2116 · A15 · UAS Pembelajaran Mesin · IF A Pagi · S-1 Teknik Informatika, Universitas Mikroskil**

Seberapa jauh angka 99% dari UTS bertahan ketika `dial toll free` berubah menjadi `d1al t0ll fr3e`? Kami memasukkan tiga versi dari setiap SMS ke dua model asli UTS dan satu model akhir UAS. **Linear SVM UTS paling akurat pada ejaan asli dan samaran ringan. LightGBM UAS paling akurat pada samaran sedang.**

[Demo dan alur presentasi](docs/project_overview.md) · [Metode dan rumus](docs/problem_formulation.md) · [Petunjuk menjalankan](reproducibility/run_instructions.md) · [Peta laporan UAS](reports/final_report/README.md)

## Dari mana angka 99% berasal?

UTS melaporkan **validasi**. Linear SVM benar pada 6.020 ham dan 3.837 spam, sehingga (6.020 + 3.837) / 9.955 = **99,02%**. Kedua pipeline UTS menghasilkan ulang seluruh prediksi yang tercatat di [arsip UTS](data/external/). Ketika ejaan diubah ke tingkat sedang, 75 spam yang awalnya tertangkap menjadi lolos dan 5 kembali tertangkap. [Angka validasi lengkap](experiments/baseline/validation_metrics.csv).

## Hasil pada 10.032 SMS test yang sama

**Tabel 1. Akurasi dan kesalahan setiap pipeline.** Kolom terakhir menghitung seluruh spam yang lolos dan ham yang salah diblokir pada samaran sedang. Skor test ketiga pipeline diukur saat UAS. UTS dahulu menyisihkan test.

| Pipeline | Asli | Ringan | Sedang | Penurunan asli ke sedang | FN / FP sedang |
| --- | ---: | ---: | ---: | ---: | ---: |
| UTS · Logistic Regression | 98,63% | 98,09% | 97,10% | 1,54 poin | 181 / 110 |
| UTS · Linear SVM | **99,45%** | **99,29%** | 98,82% | 0,63 poin | 103 / 15 |
| UAS · LightGBM F1 | 99,15% | 99,15% | **99,15%** | 0,00 poin | 54 / 31 |

![Gambar 2. Akurasi dan recall spam terhadap samaran](results/figures/02_robustness.png)

Dari 3.845 spam, SVM melewatkan 31 pada ejaan asli. Sebanyak 72 spam tambahan lolos saat disamarkan sedang dan tidak ada yang pulih, sehingga totalnya 103. LightGBM melewatkan 54 spam di ketiga kondisi. Pada samaran sedang, LightGBM menangkap **49 spam lebih banyak** daripada SVM dengan konsekuensi **16 ham lebih banyak salah diblokir**. Selisih bersihnya 33 SMS benar dari 10.032.

![Gambar 3. Confusion matrix model UAS](results/figures/03_confusion.png)

Akurasi LightGBM = (6.156 + 3.791) / 10.032 = **99,15%**. Recall spam = 3.791 / 3.845 = **98,60%**. Sebanyak 85 prediksi masih salah. Tidak satu pun prediksi LightGBM berubah di antara tiga kondisi. Normalisasi dan huruf kecil memulihkan 9.856 dari 9.941 SMS yang berubah pada samaran sedang. Hasil ini terbatas pada pemetaan huruf–angka yang diuji.

[Prediksi per ID](results/evaluation/test_predictions.csv) · [Teks berpasangan](data/processed/evasion_test_pairs.csv) · [Metrik](results/evaluation/test_metrics.csv) · [Kasus salah](results/error_analysis/test_errors.csv)

## Cara memilih model

1. Pertahankan [pembagian UTS](docs/dataset_description.md). Sebanyak 46.301 SMS untuk train, 9.955 untuk validasi dan 10.032 untuk test. Dummy kelas mayoritas mencapai akurasi validasi 60,76% dan recall spam 0%.
2. Bandingkan ComplementNB dan LightGBM pada TF-IDF kata dan karakter (F0), tambah normalisasi (F1), lalu tambah 10 fitur leksikal (F2). Kode **F1** adalah nama konfigurasi fitur. **Macro-F1** adalah ukuran performa. [Eksperimen fitur](experiments/feature_experiments/ablation.csv) memilih F1.
3. Cari dua nilai parameter per model pada tiga fold train. [Grid search](experiments/hyperparameter_tuning/grid.csv) memilih alpha 0,1 dan 31 daun maksimum. [Seleksi validasi](experiments/model_comparison/ranking.csv) memilih LightGBM dengan Macro-F1 minimum 0,986073 dibandingkan 0,971254 untuk ComplementNB.
4. Simpan [pipeline akhir](models/final_model/) pada notebook 08. Notebook 09 mengukur test, mengacak kelompok fitur dan mencatat kesalahan. Pembagian test ini pernah dipakai pada [versi UAS sebelumnya](https://github.com/noitsume/Machine-Learning-A15_Spam-Pesan/tree/13b8a9b978ddd9ef1a1e0c70705b7ae52bd7a824). Hasil saat ini merupakan evaluasi ulang pada data yang sama.

## Jalankan dari folder proyek

Setelah [menyiapkan lingkungan Python](reproducibility/run_instructions.md), gunakan perintah pertama untuk demo satu SMS. Perintah berikutnya memverifikasi model tersimpan dan perintah terakhir menjalankan sembilan notebook.

```powershell
.\.venv\Scripts\python.exe reproducibility/demo.py --id 2005
.\.venv\Scripts\python.exe reproducibility/run_all.py --verify
.\.venv\Scripts\python.exe reproducibility/run_all.py
```

Pengukuran lokal sekali jalan memerlukan **12,9 detik** untuk verifikasi atau **5 menit 36 detik** untuk seluruh eksperimen beserta verifikasi, di luar instalasi. Waktu bergantung pada perangkat.

## Identitas kelompok A15

| Anggota | NIM |
| --- | --- |
| Julian Caesar Eben Ezer Simorangkir | 231111575 |
| Howard Farrel Hura | 231111644 |
| Kevin Luther Kiyosaki Gultom | 231111131 |

[Sumber Super SMS Dataset](https://github.com/smspamresearch/spstudy) · [Repository UTS](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan) · [Repository UAS](https://github.com/noitsume/Machine-Learning-A15_Spam-Pesan) · [Referensi](docs/references.md)
