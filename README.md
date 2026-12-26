# A15 · Spam Pesan | UAS Milestone 2

**IF2116 · Machine Learning · IF A Pagi · Universitas Mikroskil**

> Kandidat final kami di UTS, Linear SVM, mencapai akurasi **99,02%** pada data validasi SuperSMS. Apakah model itu masih mengenali pesan yang sama ketika ejaannya disamarkan?

[Milestone 1 · UTS](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan/tree/UTS) · [Demo offline](results/demo.html) · [Alur presentasi](docs/project_overview.md) · [Desain eksperimen](docs/problem_formulation.md) · [Cara menjalankan](reproducibility/run_instructions.md)

## 1. Mulai dari berkas SVM yang benar-benar dipakai saat UTS

[Notebook 01](notebooks/01_data_understanding.ipynb) memuat [model asli beserta konfigurasi](data/external/README.md). Seluruh **9.955 prediksi** cocok dengan arsip. [Akurasi validasi](experiments/baseline/uts_validation_metrics.csv) berasal dari (6.020 ham benar + 3.837 spam benar) / 9.955 = **99,02%**. Ada 29 ham salah blokir dan 69 spam lolos.

**Tabel 1. Satu promosi dari tujuh contoh UTS.** LinearSVC memberi label spam jika skor keputusan positif.

| SMS buatan kelompok | Skor UTS | Keputusan |
| --- | ---: | --- |
| Discount 40% in every product just for today! | +0,120711 | Spam |
| D1scount 40% in every pr0duct just for t0day! | −0,176023 | Ham |

Pergantian tiga huruf mengubah keputusan. [Ketujuh contoh](results/evaluation/examples.csv) tidak memiliki label acuan. Untuk mengetahui seberapa sering prediksi berubah, kami menguji semua SMS test berlabel secara berpasangan setelah kandidat UAS dikunci.

**Preprocessing UTS.** Normalisasi Unicode NFKC dan perapian spasi, lalu TF-IDF huruf kecil untuk kata 1–2 gram (maksimal 30.000 fitur) dan karakter 3–5 gram (50.000). Kedua blok memakai min_df=2, sublinear TF, smooth IDF dan norma L2. Angka di dalam kata tetap ada. LinearSVC memakai C=1, L2, squared hinge, dual=auto, toleransi 0,0001, maksimal 5.000 iterasi dan seed 42. Kami memeriksa SHA-256 serta parameter model sebelum memakai prediksi UTS.

## 2. Dua algoritma UTS dan satu penantang baru

Logistic Regression yang semula hanya memakai kata dan Linear SVM berasal dari UTS. LightGBM menjadi penantang baru. Ketiganya dilatih ulang dengan masukan yang sama. SVM arsip tetap terpisah dari peringkat.

1. **Audit data.** Dari [67.010 baris](docs/dataset_description.md), 116 bermasalah, 606 memiliki pola lintas bagian dan 3 ID train tambahan bertabrakan setelah normalisasi. Tersisa **46.298 train, 9.955 validasi dan 10.032 test**. ID validasi dan test sama dengan UTS.
2. **Pilih fitur.** F0 memakai TF-IDF dengan batas 10.000 fitur kata dan 15.000 fitur karakter. F1 menormalkan campuran huruf dan angka sebelum TF-IDF. F2 menambahkan sepuluh ciri leksikal yang dihitung dari teks sebelum normalisasi. [Rerata Macro-F1 validasi](experiments/feature_experiments/feature_ranking.csv) untuk F0, F1 dan F2 berturut-turut 0,988531, 0,988566 dan **0,989625**. F2 terpilih untuk ketiganya.
3. **Tuning pada train.** Linear SVM dan Logistic Regression masing-masing mencoba C=1, C=0,25 dan C=4. LightGBM mencoba 31, 15 dan 63 daun. Setiap model mendapat tiga nilai dan tiga fold berkelompok yang identik. Di setiap fold, kosakata, IDF dan skala dipelajari dari bagian latih. [Prediksi per ID](experiments/hyperparameter_tuning/fold_ids.csv) → [matriks kesalahan per fold](experiments/hyperparameter_tuning/fold_metrics.csv) → [rerata CV](experiments/hyperparameter_tuning/grid.csv).
4. **Pilih model.** Latih ulang dengan parameter terpilih pada seluruh train. [Notebook 08](notebooks/08_model_comparison.ipynb) menentukan peringkat dari Macro-F1 validasi asli. Test dan samaran tidak masuk seleksi.

**Tabel 2. Pemilihan kandidat F2 setelah 27 pelatihan CV.** CV memilih parameter tiap model. Validasi asli memilih model akhir.

| Kandidat | Parameter | Macro-F1 CV | Macro-F1 validasi | Ham salah blokir | Spam lolos |
| --- | --- | ---: | ---: | ---: | ---: |
| Linear SVM | C = 0,25 | 0,990599 | 0,990398 | 26 | 65 |
| LightGBM | 31 daun | 0,991328 | 0,989880 | 39 | 57 |
| Logistic Regression | C = 4 | 0,989894 | 0,989657 | 28 | 70 |

**Linear SVM terpilih.** LightGBM menangkap delapan spam lebih banyak, sekaligus salah memblokir 13 ham lebih banyak dibanding SVM pada validasi. [Peringkat](experiments/model_comparison/ranking.csv) · [Konfigurasi final](models/model_config.json) · [Model final](models/final_model/final_model.joblib)

## 3. Kembali ke pertanyaan pembuka

**Tabel 3. Akurasi pada 10.032 ID test yang sama.** Gunakan baris SMS asli sebagai pembanding tiap kolom. Nilai gangguan adalah rata-rata tiga seed. Model UTS menggunakan 46.301 ID train dan kosakata lamanya. Kolom berikutnya memakai protokol UAS.

| Kondisi | SVM UTS asli | SVM UAS | Logistic Regression | LightGBM |
| --- | ---: | ---: | ---: | ---: |
| SMS asli | 99,45% | 99,49% | 99,48% | 99,37% |
| Huruf menjadi angka | 99,08% | 99,24% | 99,23% | 98,73% |
| Tukar huruf | 99,06% | 99,07% | 98,96% | 99,07% |
| Sisipan titik | 98,98% | 98,99% | 98,93% | 99,20% |
| Campuran per kata | 99,04% | 99,32% | 99,23% | 99,24% |

[Akurasi lengkap](results/tables/uts_uas_accuracy_pct.csv) · [UTS per seed](results/evaluation/uts_stress_by_seed.csv) · [UAS per seed](results/evaluation/stress_by_seed.csv) · [Checksum input](results/evaluation/stress_inputs.csv) · [Kontrol F0–F2](results/evaluation/stress_mean.csv)

- Pada SVM arsip, spam yang lolos berubah dari **31** pada test asli menjadi rata-rata **76,3** saat huruf diganti angka. Pergantian ejaan dapat membalik keputusan meski mayoritas prediksi tetap benar.
- Setiap seed mengubah 9.929 SMS, termasuk seluruh 3.845 spam. Sebanyak 103 ham tanpa kata yang memenuhi syarat tetap dihitung. Tiga seed mengulang ID yang sama. Aturan digit beririsan dengan normalisasi UAS. Uji tukar huruf dan titik membantu menilai gangguan di luar aturan itu.
- Selisih antara SVM arsip dan UAS mencakup perubahan data train, kosakata, fitur dan C. Untuk melihat pengaruh normalisasi saja, bandingkan F0 dengan F1 pada algoritma dan parameter UAS yang sama.

![Gambar 1. Matriks kesalahan ketiga kandidat UAS pada SMS asli](results/figures/02_original.png)

**Gambar 1.** Dari 10.032 SMS asli, SVM membuat 51 kesalahan, Logistic Regression 52 dan LightGBM 63. Akurasi SVM = (6.172 + 3.809) / 10.032 = 99,49%. Macro-F1 adalah rerata F1 ham dan spam, yaitu 0,994618. [Prediksi per ID](results/evaluation/original_predictions.csv) · [Daftar kesalahan](results/error_analysis/original_errors.csv) · [Pengacakan blok fitur](results/tables/permutation.csv)

![Gambar 2. Rata-rata kesalahan pada empat gangguan buatan](results/figures/03_stress.png)

**Gambar 2.** Pada sisipan titik, LightGBM meloloskan rata-rata 29,3 spam lebih sedikit dan salah memblokir 8,3 ham lebih banyak dibanding SVM UAS. [Diagnosis per fitur](results/evaluation/dot_diagnostics/README.md) menunjukkan dua contoh dengan hasil berlawanan.

**Tabel 4. SMS asli dengan indikasi ejaan yang tidak biasa.** Ada 233 spam dan 70 ham di antara 303 pesan yang ditandai otomatis. Teks dibiarkan apa adanya.

| Model | Ham salah blokir | Spam lolos | Total salah |
| --- | ---: | ---: | ---: |
| SVM UTS (arsip) | 0 | 2 | 2 |
| LightGBM | 1 | 0 | 1 |
| Linear SVM | 1 | 1 | 2 |
| Logistic Regression | 1 | 1 | 2 |

[Penanda](docs/dataset_description.md) dapat menangkap kode produk atau singkatan. [Kedua kelompok SMS asli](results/evaluation/uts_uas_natural.csv) memiliki komposisi kelas berbeda. Niat pengirim tidak diketahui. Pada salinan sintetis kami mewarisi label sumber tanpa pemeriksaan manusia per variasi. Test sudah pernah dievaluasi pada versi proyek sebelumnya. Pengujian pada pesan baru masih diperlukan.

## 4. Reproduksi dan identitas A15

[Instalasi dan urutan notebook 01–09](reproducibility/run_instructions.md) · [Versi lingkungan](reproducibility/environment.txt) · [Referensi](docs/references.md)

```powershell
.\.venv\Scripts\python.exe reproducibility/demo.py --condition dot --id 25801
.\.venv\Scripts\python.exe reproducibility/run_all.py --verify
.\.venv\Scripts\python.exe reproducibility/run_all.py
```

Satu eksekusi notebook 01-09 beserta verifikasi dan ekspor demo memerlukan **10 menit 56 detik** pada mesin uji. Instalasi terpisah.

Folder `reports/M2` hingga `M7` dan `reports/final_report` disediakan untuk PDF yang akan ditambahkan kemudian. Hasil notebook dan demo tersedia di [results](results/).

| Anggota | NIM |
| --- | --- |
| Julian Caesar Eben Ezer Simorangkir | 231111575 |
| Howard Farrel Hura | 231111644 |
| Kevin Luther Kiyosaki Gultom | 231111131 |

S-1 Teknik Informatika, Universitas Mikroskil · [Super SMS Dataset](https://github.com/smspamresearch/spstudy) · [Repository kelompok, branch UAS](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan/tree/UAS)
