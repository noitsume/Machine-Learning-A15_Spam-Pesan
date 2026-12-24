# A15 · Alur presentasi lima menit

**Judul proyek** — Ketahanan klasifikasi SMS spam terhadap penyamaran ejaan. IF2116, IF A Pagi, Universitas Mikroskil. [Anggota dan NIM](../README.md#identitas-kelompok-a15).

## Menit 1 · Buka dengan satu SMS

> Di UTS kami mendapatkan akurasi validasi 99,02%. Kalau penulis spam mengganti beberapa huruf dengan angka tanpa mengubah maksud pesannya, apakah keputusan model masih sama?

Jalankan dari folder proyek dalam lingkungan yang sudah disiapkan.

```powershell
.\.venv\Scripts\python.exe reproducibility/demo.py --id 2005
```

**Tabel 1. SMS test nomor 2005, berlabel spam.** Pada samaran sedang SVM menganggap pesan ini ham. LightGBM mempertahankan prediksi spam. Logistic Regression UTS juga benar pada pesan ini.

| Kondisi | Teks | SVM UTS | LightGBM UAS |
| --- | --- | --- | --- |
| Asli | `dial toll free and get best fit offers` | Spam | Spam |
| Ringan | `d1al toll fr3e and get best fit offers` | Spam | Spam |
| Sedang | `d1al t0ll fr3e and get best fit 0ff3rs` | Ham | Spam |

ID ini sekadar contoh. Untuk menyimpulkan hasil, hitung seluruh SMS dari [pasangan test](../data/processed/evasion_test_pairs.csv) dan [prediksi per ID](../results/evaluation/test_predictions.csv).

## Menit 2 · Jelaskan data dan pembanding

- UTS membandingkan Logistic Regression berbasis kata dengan Linear SVM berbasis kata dan karakter. UTS baru mencoba beberapa contoh penyamaran. SVM benar pada 9.857 dari 9.955 pesan validasi. Kedua model lama cocok dengan arsip per ID.
- UAS mempertahankan data dan pemisahan pola. Dari 67.010 baris, 116 dibuang saat pembersihan dan 606 saat karantina. Sisa 66.288 terbagi menjadi 46.301 train, 9.955 validasi dan 10.032 test. [Gambar 1 dan EDA](dataset_description.md).
- Setiap ham dan spam dibuatkan dua versi samaran dari teks asli. Label dan ID tetap. Satu SMS memiliki tiga kondisi, sehingga ukuran test tetap 10.032. Kelas mayoritas saja menghasilkan akurasi validasi 60,76% dan gagal mendeteksi semua spam.

## Menit 3 · Tunjukkan alasan memilih fitur dan model

**Tabel 2. Macro-F1 validasi sebelum tuning.** Dua angka di tiap kolom adalah skor asli dan sedang. Untuk setiap model ambil skor yang lebih kecil, kemudian rata-ratakan dua nilai tersebut. [Buka perhitungan](../experiments/feature_experiments/feature_ranking.csv).

| Fitur | ComplementNB | LightGBM | Rata-rata minimum |
| --- | ---: | ---: | ---: |
| F0 · TF-IDF kata dan karakter | 0,9695 / 0,9646 | 0,9817 / 0,9585 | 0,9616 |
| F1 · F0 dengan normalisasi | 0,9697 / 0,9697 | 0,9835 / 0,9835 | **0,9766** |
| F2 · F1 ditambah 10 ciri gaya | 0,9702 / 0,9687 | 0,9866 / 0,9748 | 0,9717 |

Pada LightGBM dengan parameter tetap, F0 ke F1 mengurangi spam lolos dari 377 ke 109 saat samaran sedang. F2 menguranginya lagi menjadi 37, tetapi ham salah diblokir naik dari 47 ke 204. Ciri seperti rasio digit dihitung dari teks sebelum normalisasi, sehingga penyamaran dapat mengubahnya. Ini dugaan mekanisme yang konsisten dengan hasil, tanpa bukti bahwa satu fitur tertentu penyebab tunggalnya.

Grid kecil di train memilih alpha 0,1 dan batas 31 daun. Contohnya, [tiga skor LightGBM](../experiments/hyperparameter_tuning/fold_scores.csv) pada 31 daun menghasilkan (0,986098 + 0,987531 + 0,984509) / 3 ≈ 0,986046. Pada 15 daun rata-ratanya 0,983512. Setelah tuning, [Macro-F1 minimum validasi](../experiments/model_comparison/ranking.csv) LightGBM 0,986073 dan ComplementNB 0,971254. Kami mengunci LightGBM F1 sebelum uji akhir.

## Menit 4 · Hitung hasil dari confusion matrix

![Gambar 2. Perubahan akurasi dan recall](../results/figures/02_robustness.png)

Pada test, SVM unggul di ejaan asli dengan akurasi 99,45% dan samaran ringan 99,29%. Saat samaran sedang, akurasi SVM 98,82% dan LightGBM 99,15%. SVM awalnya menangkap 3.814 spam. Sebanyak 72 di antaranya lolos setelah samaran sedang, yaitu 72 / 3.814 = 1,89%. Angka ini berbeda dari total spam yang lolos, yaitu 103 / 3.845 = 2,68%.

![Gambar 3. Jumlah keputusan LightGBM pada test](../results/figures/03_confusion.png)

- Akurasi = (6.156 + 3.791) / 10.032 = **99,15%**.
- Recall spam = 3.791 / (3.791 + 54) = **98,60%**.
- Precision spam = 3.791 / (3.791 + 31) = **99,19%**.
- F1 spam = 7.582 / (7.582 + 31 + 54) = **0,988914**. F1 ham = 12.312 / (12.312 + 31 + 54) = **0,993144**. Rata-ratanya menghasilkan **Macro-F1 0,991029**.

## Menit 5 · Interpretasi dan kelemahan

Pengacakan tiga kali pada test asli menghasilkan [penurunan rata-rata Macro-F1](../results/tables/permutation.csv) **0,490970** untuk blok karakter dan **0,003059** untuk blok kata. Kami menukar seluruh baris pada satu blok sambil menjaga label dan blok lain. Prediksi LightGBM lebih bergantung pada pola karakter dalam pengujian ini. Korelasi antarciri membatasi penafsiran kontribusi tiap fitur.

**Mengapa hasil UAS sama persis?** Untuk samaran sedang, 91 ham tetap sama sejak awal. Dari 9.941 SMS yang berubah, 9.856 menjadi identik dengan versi asli setelah kedua sisi dinormalisasi dan diubah ke huruf kecil. Ada 85 yang masih berbeda, misalnya `53nd` menyerupai bentuk ordinal sehingga tidak dikembalikan menjadi `send`. Perbedaan itu tidak mengubah label keluaran model pada sampel ini. Jumlah tersebut kebetulan sama dengan 85 kesalahan klasifikasi. Hanya satu SMS berada di kedua kelompok.

**Apakah semua masalah selesai?** Lihat [contoh kesalahan](../results/error_analysis/test_errors.csv). Ganti nomor pada perintah demo dengan 10771. SMS berlabel spam tentang penambahan penerima transfer dianggap ham oleh UAS di ketiga kondisi. Pada ID 3215 kalimat santai berlabel ham justru diblokir. SVM benar untuk kedua contoh pada kondisi asli dan sedang. Kesalahan yang sudah ada tetap bertahan setelah normalisasi.

**Kesimpulan yang bisa dipertahankan.** Normalisasi memperbaiki ketahanan dua kandidat pada skenario huruf–angka yang kami buat. SVM UTS masih unggul di ejaan asli dan ringan. UAS paling akurat pada samaran sedang, tetapi memblokir lebih banyak ham daripada SVM. Pemetaan generator dan normalisasi sengaja beririsan. Test juga pernah dipakai versi UAS terdahulu. Ketahanan pada samaran berbeda dan pesan baru masih perlu diuji.

## Jika dosen meminta bukti

- **Dari mana 99,02%?** Jalankan `reproducibility/demo.py --split validation --level clean`. Lihat hasil SVM dan arsip notebook 04.
- **Mengapa model lama dan baru berbeda?** Pipeline lengkap berbeda pada algoritma, batas kosakata dan normalisasi. Bukti khusus pengaruh normalisasi berasal dari F0 ke F1 pada model yang sama.
- **Apakah kalian melatih pada SMS samaran?** Semua model UAS dilatih pada SMS train asli. Transformasi penyamaran hanya membuat pembanding evaluasi. Normalisasi F1/F2 diterapkan ketika melatih dan memprediksi.
- **Bisakah hasil diperiksa tanpa training?** Jalankan `reproducibility/run_all.py --verify`. [Instruksi lengkap](../reproducibility/run_instructions.md).
