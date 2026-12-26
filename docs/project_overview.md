# A15 · Presentasi Milestone 2 dalam lima menit

[Identitas kelompok](../README.md#4-reproduksi-dan-identitas-a15) · [Demo offline](../results/demo.html) · [Aturan eksperimen](problem_formulation.md)

## Menit 1 · Tunjukkan satu keputusan yang berubah

Buka bagian atas demo. Tunjuk angka akurasi, lalu dua ejaan pesan diskon dan tanda pada skor.

> Kandidat final kami di UTS, Linear SVM, mencapai akurasi 99,02% pada data validasi SuperSMS. Tapi apakah model yang sama sanggup mengenali pesan yang ejaannya disamarkan sehari-hari? Kami membuka kembali file SVM asli. Semua 9.955 prediksi validasi cocok dengan arsip. Pada contoh promosi ini, tiga huruf diganti angka. Skornya berubah dari positif ke negatif. Model yang semula menjawab spam kini menjawab ham.

> Contoh itu memberi kami pertanyaan, seberapa sering perubahan seperti ini terjadi pada data berlabel? Kami menyiapkan pengujian pada seluruh SMS test setelah mengunci model.

[Buka notebook 01](../notebooks/01_data_understanding.ipynb) jika ditanya. UTS merapikan Unicode dan spasi. TF-IDF kata 1–2 gram dan karakter 3–5 gram dibatasi 30.000 dan 50.000 fitur. SVM memakai C=1 tanpa aturan pemulihan huruf dari angka. [Parameter lengkap](../data/external/README.md).

## Menit 2 · Tampilkan pembagian dan alur seleksi

Tunjuk [audit data](dataset_description.md), kemudian [tabel F0–F2](../experiments/feature_experiments/feature_ranking.csv).

> Dari 67.010 baris, kami keluarkan 116 baris bermasalah, 606 baris dengan pola lintas bagian, dan tiga baris train yang bertabrakan setelah normalisasi. Tersisa 46.298 SMS train, 9.955 validasi dan 10.032 test. Dua algoritma UTS, SVM dan Logistic Regression, kami latih ulang bersama LightGBM menggunakan data dan fitur yang sama.

> F0 memakai kata dan potongan karakter. F1 menambahkan normalisasi campuran huruf dan angka. F2 juga membaca sepuluh ciri gaya tulisan. F2 mendapat rerata Macro-F1 validasi tertinggi, yaitu 0,989625. Ketiga model mendapat tiga pilihan parameter dan tiga fold train yang sama. Jadi ada 27 pelatihan untuk tuning.

## Menit 3 · Jelaskan mengapa SVM terpilih

Tampilkan [rerata tiga fold](../experiments/hyperparameter_tuning/grid.csv) dan [peringkat validasi](../experiments/model_comparison/ranking.csv).

> CV memilih C=0,25 untuk SVM, C=4 untuk Logistic Regression dan 31 daun untuk LightGBM. LightGBM mendapat skor CV tertinggi. Setelah semua kandidat dilatih ulang pada seluruh train, Macro-F1 validasi SVM mencapai 0,990398, LightGBM 0,989880 dan Logistic Regression 0,989657. Sesuai aturan yang kami tetapkan, SVM menjadi model akhir.

Jika diminta menghitung, buka [fold pertama Logistic Regression dengan C=4](../experiments/hyperparameter_tuning/fold_metrics.csv). Ada 9.353 TN, 41 FP, 111 FN dan 5.928 TP. F1 spam = 2 × 5.928 / (2 × 5.928 + 41 + 111) = 0,987342. F1 ham mengganti TP dengan TN dan menghasilkan 0,991940. Rerata keduanya 0,989641. Rata-rata ketiga fold (0,989641 + 0,989991 + 0,990051) / 3 ≈ 0,989894. [Periksa setiap ID](../experiments/hyperparameter_tuning/fold_ids.csv) pada kolom LogisticRegression_2 dan fold 1.

## Menit 4 · Bandingkan model pada SMS yang sama

Tampilkan [matriks kesalahan](../results/figures/02_original.png) lalu [tabel lengkap empat gangguan](../README.md#3-kembali-ke-pertanyaan-pembuka). Pilih digit dan sisipan titik di demo.

> Pada test asli, SVM UAS menjawab benar 6.172 ham dan 3.809 spam. Akurasinya 9.981 dibagi 10.032, yaitu 99,49%. SVM membuat 51 kesalahan dan Logistic Regression 52. Selisihnya hanya satu SMS.

> Untuk mengukur perubahan pada SVM lama, gunakan hasil test aslinya, yaitu 99,45%. Setelah huruf diganti angka, akurasinya menjadi 99,08%. Pada UAS, angka yang sama menghasilkan 99,24% untuk SVM, 99,23% untuk Logistic Regression dan 98,73% untuk LightGBM. Saat titik disisipkan, urutannya berubah. SVM UAS mencapai 98,99%, Logistic Regression 98,93% dan LightGBM 99,20%.

## Menit 5 · Jelaskan konsekuensi dan keterbatasan

Tunjuk [grafik FN dan FP](../results/figures/03_stress.png). Buka [hasil pengacakan fitur](../results/tables/permutation.csv) bila diminta.

> Saat titik disisipkan, LightGBM meloloskan rata-rata 29,3 spam lebih sedikit daripada SVM UAS, dengan tambahan 8,3 ham salah blokir. Pada SVM final, pengacakan blok karakter paling banyak menurunkan Macro-F1 rata-rata, sekitar 0,353. Artinya keputusan SVM banyak bergantung pada potongan karakter pada data ini.

> Uji angka memakai pola yang sudah dikenal normalisasi. Tiga seed mengulang pesan yang sama. Hasil ini menjelaskan ketahanan pada gangguan yang kami uji. Kami masih perlu menguji pesan baru untuk menilai penyamaran sehari-hari. Pilihan akhir tetap SVM berdasarkan validasi asli.

Perlihatkan [repo kelompok](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan/tree/UAS), [model akhir](../models/model_config.json) dan [cara verifikasi](../reproducibility/run_instructions.md).

### Cadangan untuk diskusi

**Tabel 1. Contoh berkebalikan pada seed 1042.** Kedua SMS berlabel spam. Contoh ini menjelaskan kesalahan yang berbeda pada pesan bertitik. Skor utama tetap menggunakan seluruh ID.

| ID | Potongan yang berubah | SVM UTS | SVM UAS | Logistic Regression | LightGBM |
| --- | --- | --- | --- | --- | --- |
| 25801 | account → ac.count, detail → de.tail | Ham | Ham | Ham | Spam |
| 14044 | sale → s.ale | Spam | Spam | Spam | Ham |

```powershell
.\.venv\Scripts\python.exe reproducibility/demo.py --condition dot --seed 1042 --id 25801
.\.venv\Scripts\python.exe reproducibility/demo.py --condition dot --seed 1042 --id 14044
```

## Jika dosen bertanya

- **Mengapa LightGBM lebih akurat saat diberi titik?** Penambahan ciri leksikal membalik peringkat. Tujuh dari sepuluh ciri tersebut tetap sama. Untuk menguji bagian yang merusak keputusan, kami juga mengembalikan hanya TF-IDF kata pada model F2 yang sudah dilatih. Jumlah kegagalan baru pada spam yang semula dikenali kedua model turun dari 141 ke 40 pada SVM dan dari 59 ke 35 pada LightGBM, dijumlahkan dari tiga seed. [Buka perhitungan lengkap dan contoh ID 25801 serta 14044](../results/evaluation/dot_diagnostics/README.md).
- **Apakah LightGBM belajar menghapus titik?** Tidak ada aturan penghapus titik. Pada ID 25801, potongan karakter `.co` muncul di `ac.count`. Saat hanya bobot TF-IDF potongan itu dikembalikan ke nol, skor LightGBM berbalik dari +0,03324 ke −0,48661. Efek ini menambah satu kegagalan dalam kelompok spam yang semula dikenali bersama. Temuan tersebut hanya menjelaskan satu kasus.
- **Mengapa SVM ikut dilatih ulang?** Tiga ID train harus dikarantina. Ketiga algoritma perlu mendapat data, kosakata dan perlakuan yang setara.
- **Apakah 3 seed melipatgandakan ukuran sampel?** Tetap 10.032 ID test. Angka desimal pada FN dan FP merupakan rata-rata tiga pengulangan pada pesan yang sama.
- **Mengapa tidak memilih pemenang dari test?** Test digunakan untuk menggambarkan hasil keputusan yang dibuat di validasi. Mengubah pilihan setelah melihat test akan memakai test sebagai data seleksi.
- **Apakah semua bentuk penyamaran dicakup?** Belum. Hanya tiga jenis perubahan kata dan campuran antar-kata yang diukur. Perubahan makna kalimat, bahasa dan spam baru belum diuji.
