# A15 · Presentasi lima menit

[Identitas dan NIM](../README.md#identitas-a15) · [Demo HTML](../reports/final_report/demo.html) · [Metode lengkap](problem_formulation.md)

## Menit 1 · Mulai dari satu masalah

> Model SVM kami di UTS mencapai akurasi validasi 99,02%. Kalau penulis spam mengubah ejaan, seberapa banyak keputusan model ikut berubah? Di UAS kami membandingkan algoritma SVM dengan ComplementNB dan LightGBM pada data dan fitur yang sama.

Jelaskan perbedaan angka. **99,02%** berasal dari 9.857 keputusan benar pada 9.955 pesan validasi UTS. **99,49%** merupakan hasil test SVM yang dilatih ulang di UAS. Dua angka itu memakai bagian data dan pipeline berbeda sehingga selisihnya tidak mengukur kemajuan.

## Menit 2 · Dari mana data dan modelnya?

Buka [Gambar 1 dan audit dataset](dataset_description.md). Terdapat 67.010 baris mentah. Setelah mengeluarkan 116 baris bermasalah, 606 pola lintas bagian dan 3 ID train yang identik setelah normalisasi, tersisa 66.285 SMS. Train berisi 46.298, validasi 9.955 dan test 10.032 SMS.

F0 mengukur TF-IDF kata dan karakter. F1 menormalkan ejaan sebelum TF-IDF. F2 menambahkan 10 ciri gaya yang dihitung sebelum normalisasi. [Rata-rata Macro-F1 validasi awal](../experiments/feature_experiments/feature_ranking.csv) memilih F2 sebesar 0,983453. Semua kandidat menerima matriks fitur yang sama.

Tiga model × tiga nilai parameter × tiga fold menghasilkan 27 pelatihan saat tuning. [Rerata tiga fold](../experiments/hyperparameter_tuning/grid.csv) memilih C 0,25 untuk SVM, alpha 0,01 untuk ComplementNB dan batas 31 daun untuk LightGBM. CV menentukan parameter setiap model. [Validasi asli](../experiments/model_comparison/ranking.csv) menentukan pemenang. SVM memperoleh Macro-F1 0,990398 dan LightGBM 0,989880. LightGBM menangkap 8 spam lebih banyak, tetapi memblokir 13 ham lebih banyak. Kami mengunci SVM sebelum menilai test.

## Menit 3 · Hitung skor dari pesan asli

![Gambar 2. Confusion matrix seluruh kandidat](../results/figures/02_original.png)

Pada SVM, 6.172 ham benar (TN), 3.809 spam benar (TP), 15 ham salah blokir (FP) dan 36 spam lolos (FN).

- Akurasi = (TN + TP) / N = 9.981 / 10.032 = **99,49%**.
- Recall spam = TP / (TP + FN) = 3.809 / 3.845 = **99,06%**.
- Precision spam = TP / (TP + FP) = 3.809 / 3.824 = **99,61%**.
- F1 spam = 2TP / (2TP + FP + FN) = 0,993350. F1 ham = 2TN / (2TN + FP + FN) = 0,995885.
- Macro-F1 = rata-rata F1 spam dan ham = **0,994618**. Kedua kelas punya bobot yang sama.

Pilih kelompok dengan indikasi ejaan pada demo. Dari 303 SMS, LightGBM salah satu kali dan SVM dua kali. Hanya satu SMS yang membedakannya. Penanda bentuk tulisan belum membuktikan niat penyamaran.

## Menit 4 · Tunjukkan kapan LightGBM membantu

Pilih F2 dan kondisi sisipan titik. Pada tiap pengulangan, seluruh kandidat menerima pesan dan posisi gangguan yang sama. Pada kondisi ini LightGBM memperoleh rata-rata akurasi **99,20%**, SVM **98,99%**, dan ComplementNB **97,62%**. LightGBM menangkap rata-rata 29,3 spam lebih banyak daripada SVM sekaligus salah memblokir 8,3 ham lebih banyak.

**Tabel 1. Dua contoh berkebalikan pada seed 1042.** Kedua SMS berlabel spam dan dikenali ketiga model sebelum disamarkan. Contoh dipilih untuk menjelaskan mekanisme. Tabel skor utama tetap mencakup semua ID.

| ID | Asli | Setelah sisipan | SVM | LightGBM | ComplementNB |
| --- | --- | --- | --- | --- | --- |
| 25801 | The account may be suspend Click for detail | The ac.count may be suspen.d Click for de.tail | Ham | Spam | Spam |
| 14044 | new number for sale contact | new number for s.ale contact | Spam | Ham | Spam |

```powershell
.\.venv\Scripts\python.exe reproducibility/demo.py --condition dot --seed 1042 --id 25801
.\.venv\Scripts\python.exe reproducibility/demo.py --condition dot --seed 1042 --id 14044
```

Pada seed ini, 37 spam awalnya lolos dari LightGBM. Setelah penyisipan, 29 spam baru lolos dan 1 kembali tertangkap. Hasilnya 37 + 29 − 1 = 65 FN. [Prediksi dan perubahan per seed](../results/evaluation/stress_by_seed.csv).

## Menit 5 · Sampaikan batas hasil

![Gambar 3. Rerata kesalahan dari tiga seed](../results/figures/03_stress.png)

Bandingkan F1 dan F2 pada LightGBM dengan batas 31 daun yang sama. Saat disisipi titik, penambahan ciri leksikal mengurangi spam yang lolos dari 102,3 menjadi 59,3 per pengulangan. Saat huruf diganti angka, salah blokir justru naik dari 30 menjadi 110,7. Cabang leksikal tetap melihat digit tambahan meski cabang TF-IDF sudah menormalkannya. Perbandingan ini menguji satu blok berisi sepuluh ciri. Kita belum mengisolasi satu ciri tertentu sebagai penyebab.

Pada model akhir SVM, [tiga pengacakan](../results/tables/permutation.csv) menurunkan Macro-F1 test asli rata-rata 0,352524 untuk karakter, 0,053158 untuk kata dan 0,008418 untuk leksikal. Model paling bergantung pada blok karakter dalam pengujian ini. Korelasi antarfitur membatasi penafsiran. Pada [kasus asli](../results/error_analysis/original_errors.csv), ID 36834 berlabel ham dengan kalimat singkat tentang pesanan salah diblokir. ID 4899 berlabel spam tetapi terdengar seperti percakapan tentang jaket dan lolos dari SVM.

**Kesimpulan.** SVM paling baik menurut keputusan validasi asli. Pada gangguan buatan, keunggulan LightGBM paling jelas untuk sisipan titik. Hasil tukar huruf praktis seri. Gangguan angka memakai aturan yang diketahui normalisasi, jadi jangan menggeneralisasi ke semua bentuk penyamaran. Test pernah dievaluasi sebelumnya. Bukti independen akan memerlukan pesan baru.

## Jika dosen bertanya

- **Mengapa LightGBM lebih akurat saat diberi titik?** Penambahan ciri leksikal membalik peringkat. Tujuh dari sepuluh ciri tersebut tetap sama. Untuk menguji bagian yang merusak keputusan, kami juga mengembalikan hanya TF-IDF kata pada model F2 yang sudah dilatih. Jumlah kegagalan baru pada spam yang semula dikenali kedua model turun dari 141 ke 40 pada SVM dan dari 59 ke 35 pada LightGBM, dijumlahkan dari tiga seed. [Buka perhitungan lengkap dan contoh ID 25801 serta 14044](../results/evaluation/dot_diagnostics/README.md).
- **Apakah LightGBM belajar menghapus titik?** Tidak ada aturan penghapus titik. Pada ID 25801, potongan karakter `.co` muncul di `ac.count`. Saat hanya bobot TF-IDF potongan itu dikembalikan ke nol, skor LightGBM berbalik dari +0,03324 ke −0,48661. Efek ini menambah satu kegagalan dalam kelompok spam yang semula dikenali bersama. Temuan tersebut hanya menjelaskan satu kasus.
- **Mengapa SVM ikut dilatih ulang?** Tiga ID train harus dikarantina. Ketiga algoritma perlu mendapat data, kosakata dan perlakuan yang setara.
- **Apakah 3 seed melipatgandakan ukuran sampel?** Tetap 10.032 ID test. Angka desimal pada FN dan FP merupakan rata-rata tiga pengulangan pada pesan yang sama.
- **Mengapa tidak memilih pemenang dari test?** Test digunakan untuk menggambarkan hasil keputusan yang dibuat di validasi. Mengubah pilihan setelah melihat test akan memakai test sebagai data seleksi.
- **Apakah semua bentuk penyamaran dicakup?** Belum. Hanya tiga jenis perubahan kata dan campuran antar-kata yang diukur. Perubahan makna kalimat, bahasa dan spam baru belum diuji.
