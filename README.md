# Machine Learning-A15_Spam Pesan

**IF2116 · A15 · IF A Pagi · UAS Pembelajaran Mesin · Universitas Mikroskil**

Seberapa tahan penyaring spam saat penulis mengubah ejaan SMS? **Linear SVM terpilih pada validasi asli. LightGBM paling akurat saat titik disisipkan di tengah kata pada ketiga pengulangan.** Kami memisahkan kedua hasil agar tantangan buatan tidak memengaruhi keputusan model final.

[Laporan UAS PDF](reports/final_report/Laporan_UAS_IF2116_A15.pdf) · [Bukti sisipan titik](results/evaluation/dot_diagnostics/README.md) · [Demo interaktif untuk diunduh](reports/final_report/demo.html) · [Alur presentasi lima menit](docs/project_overview.md) · [Metode](docs/problem_formulation.md) · [Cara menjalankan](reproducibility/run_instructions.md) · [Peta laporan](reports/final_report/README.md)

## Satu kandidat UTS dan dua kandidat UAS

LinearSVC adalah algoritma terbaik UTS. Kami melatih ulang LinearSVC, ComplementNB dan LightGBM pada 46.298 SMS yang sama. Pembagian UTS dipertahankan kecuali tiga ID train yang identik dengan validasi atau test setelah normalisasi. Sebanyak 9.955 SMS dipakai untuk validasi dan seluruh 10.032 SMS test tetap dinilai. [Audit dari 67.010 baris mentah](docs/dataset_description.md).

**Tabel 1. Pemilihan model dari SMS validasi asli.** Semua kandidat memakai F2, yaitu TF-IDF kata dan karakter setelah normalisasi ditambah 10 fitur gaya dari SMS sebelum normalisasi. Masing-masing mendapat tiga pilihan parameter dan tiga fold train. Keputusan berdasarkan Macro-F1 validasi asli tertinggi.

| Kandidat | Parameter terpilih | Rerata Macro-F1 CV | Macro-F1 validasi | Ham salah blokir | Spam lolos |
| --- | --- | ---: | ---: | ---: | ---: |
| **LinearSVC** | C 0,25 | 0,990599 | **0,990398** | 26 | 65 |
| LightGBM | Maks. 31 daun | **0,991328** | 0,989880 | 39 | 57 |
| ComplementNB | alpha 0,01 | 0,976652 | 0,972088 | 176 | 90 |

[Skor per fold](experiments/hyperparameter_tuning/fold_scores.csv) · [Hasil validasi](experiments/model_comparison/ranking.csv) · [Keputusan tersimpan](models/model_config.json) · [Pipeline final](models/final_model/final_model.joblib)

## Hasil utama pada SMS asli

![Gambar 2. Confusion matrix ketiga model di test asli](results/figures/02_original.png)

LinearSVC menghasilkan 51 kesalahan, LightGBM 63 dan ComplementNB 219. Untuk LinearSVC, akurasi = (6.172 + 3.809) / 10.032 = **99,49%**, recall spam = 3.809 / 3.845 = **99,06%** dan Macro-F1 = **0,994618**.

Pada 303 pesan asli dengan indikasi ejaan tidak biasa, LightGBM melewatkan 0 dari 233 spam dan salah memblokir 1 dari 70 ham. SVM melewatkan 1 spam dan salah memblokir 1 ham. Selisihnya hanya satu SMS. Penanda otomatis dapat mencakup kode produk dan singkatan. Ini tidak cukup untuk membuktikan keunggulan pada penyamaran alami.

[Hitungan utama](results/evaluation/original_metrics.csv) · [Prediksi per ID](results/evaluation/original_predictions.csv) · [Kedua subset](results/evaluation/natural_subsets.csv) · [Kesalahan](results/error_analysis/original_errors.csv)

## Hasil pendukung pada salinan SMS

**Tabel 2. Akurasi F2 pada 10.032 ID yang sama.** Baris gangguan memakai rata-rata tiga seed. Tiap pengulangan mengubah 9.929 SMS termasuk semua spam. Sebanyak 103 ham tidak memiliki kata sasaran dan tetap ikut dihitung.

| Kondisi | LinearSVC | ComplementNB | LightGBM |
| --- | ---: | ---: | ---: |
| Asli | 99,49% | 97,82% | 99,37% |
| Huruf menjadi angka | 99,24% | 97,73% | 98,73% |
| Tukar dua huruf | 99,07% | 97,45% | 99,07% |
| Sisipan titik | 98,99% | 97,62% | **99,20%** |
| Campuran per kata | 99,32% | 97,65% | 99,24% |

![Gambar 3. Perbandingan jumlah kesalahan per gangguan](results/figures/03_stress.png)

- **Sisipan titik.** LightGBM melewatkan rata-rata 59,3 spam dibanding 88,7 pada SVM. Konsekuensinya, LightGBM salah memblokir 20,7 ham dibanding 12,3 pada SVM. Secara bersih LightGBM benar pada rata-rata 21 SMS lebih banyak per pengulangan.
- **Tukar huruf.** Hasil keduanya hampir seri. Selisih bersih hanya satu prediksi benar setelah menjumlahkan tiga pengulangan atas ID yang sama. Model yang unggul berubah antarseed.
- **Huruf menjadi angka.** Untuk LightGBM, penambahan fitur leksikal dari F1 ke F2 mengurangi rata-rata spam lolos dari 50 ke 16,7 dan menaikkan salah blokir dari 30 ke 110,7. Ciri gaya tetap membaca digit pada teks sebelum normalisasi.

[Semua hasil per seed](results/evaluation/stress_by_seed.csv) · [Rerata dan rentang](results/evaluation/stress_mean.csv) · [Perbandingan berpasangan](results/evaluation/paired_comparison.csv) · [Prediksi per ID](results/evaluation/stress_predictions.csv)

Uji sintetis memakai label asli dan mengasumsikan makna tetap. Pemetaan angka sengaja beririsan dengan aturan normalisasi. Tidak ada pemeriksaan manusia untuk seluruh variasi. Test sudah pernah digunakan pada versi sebelumnya, sehingga hasil ini merupakan evaluasi ulang. Generalisasi pada pesan baru masih perlu diuji.

## Mengapa peringkat berbalik pada sisipan titik?

Dengan TF-IDF setelah normalisasi (F1), LightGBM membuat rata-rata 125,3 kesalahan dan SVM 107. Setelah keduanya dilatih dengan 10 ciri leksikal tambahan (F2), jumlahnya menjadi 80 dan 101. Tujuh ciri tetap sama setelah penyisipan. Model LightGBM lebih sensitif terhadap pengacakan blok leksikal pada salinan bertitik.

Pada 3.792 spam yang semula dikenali bersama, tiga pengulangan menghasilkan 141 kejadian spam baru lolos pada SVM dan 59 pada LightGBM. Saat hanya TF-IDF kata dikembalikan ke nilai asli tanpa melatih ulang, angkanya menjadi 40 dan 35. Perbedaan respons terhadap perubahan fitur kata menjelaskan sebagian besar selisih pada kelompok ini. Pengujian setelah evaluasi ini tidak mengubah pilihan model.

[Jawaban untuk dosen dan dua contoh berkebalikan](results/evaluation/dot_diagnostics/README.md) · [Notebook 09, Tabel 16–19](notebooks/09_final_model_evaluation.ipynb) · [Kode diagnosis](src/dot_diagnostics.py)

## Demo dan reproduksi

Unduh `reports/final_report/demo.html` dan buka di browser. Pilih kondisi, fitur, seed dan nama model untuk melihat rumusnya. Untuk perintah di bawah, ikuti [instalasi Python](reproducibility/run_instructions.md) terlebih dahulu.

```powershell
.\.venv\Scripts\python.exe reproducibility/demo.py --condition dot --id 25801
.\.venv\Scripts\python.exe reproducibility/run_all.py --verify
.\.venv\Scripts\python.exe reproducibility/run_all.py
```

Sebelum penambahan diagnosis titik, sembilan notebook dan pemeriksaan hasil memerlukan 8 menit 59 detik di komputer uji. Setelah penambahan, notebook 09 saja memerlukan 2 menit 37 detik dan verifikasi terpisah 18,7 detik. Durasi keseluruhan versi baru belum diukur dalam satu eksekusi. [Rincian waktu](reproducibility/environment.txt).

## Identitas A15

| Anggota | NIM |
| --- | --- |
| Julian Caesar Eben Ezer Simorangkir | 231111575 |
| Howard Farrel Hura | 231111644 |
| Kevin Luther Kiyosaki Gultom | 231111131 |

S-1 Teknik Informatika, Universitas Mikroskil · [Super SMS Dataset](https://github.com/smspamresearch/spstudy) · [Repository UTS](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan) · [Repository UAS](https://github.com/noitsume/Machine-Learning-A15_Spam-Pesan) · [Referensi](docs/references.md)
