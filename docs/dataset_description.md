# A15 · Dari 67.010 baris ke 66.288 SMS

[Super SMS Dataset](https://github.com/smspamresearch/spstudy) dibaca dari `super_sms_dataset.csv` dalam cp1252. Kolom `SMSes` berisi pesan, `Labels` memakai 0 untuk ham dan 1 untuk spam. ID adalah posisi baris data mulai dari nol.

1. Normalisasi Unicode NFKC dan rapikan spasi. Pertahankan angka, kapital dan tanda baca. Periksa konflik label pada teks yang sama setelah casefold.
2. [Audit pembersihan](../data/processed/baris_dikeluarkan.csv) berisi 116 baris dengan satu alasan akhir per baris. Ada 95 duplikat, 19 masalah decoding, 1 teks kosong dan 1 label tidak valid. Kondisi dapat tumpang tindih.
3. Ikuti pembagian awal UTS, samakan URL dan surel, lalu buang angka serta karakter di luar a–z untuk membentuk kunci pola. Jika pola lintas bagian, dahulukan test, kemudian validasi, lalu train. [Karantina](../data/processed/pola_lintas_split_dikeluarkan.csv) mengeluarkan 606 baris. Kunci yang berbeda masih mungkin mewakili pesan dengan maksud serupa.
4. Pastikan ID, teks hasil casefold dan kunci pola tidak bocor antarbagian. Hash [manifest](../data/processed/pembagian_data.csv) sama dengan UTS. Fold CV memakai kelompok ini juga.

**Tabel 1. Pembagian final yang dipakai oleh kedua proyek**

| Bagian | Ham | Spam | Total | Peran |
| --- | ---: | ---: | ---: | --- |
| Train | 28.181 | 18.120 | 46.301 | EDA, pemrosesan fitur, CV dan pelatihan |
| Validasi | 6.049 | 3.906 | 9.955 | Audit UTS, ablation dan seleksi UAS |
| Test | 6.187 | 3.845 | 10.032 | Evaluasi ulang tiga pipeline setelah seleksi |

**Gambar 1. Distribusi kelas dan panjang SMS latih**

![Jumlah ham dan spam serta histogram panjang SMS](../results/figures/01_eda.png)

SMS spam di train rata-rata memuat 142,34 karakter dan 2,64 digit. Ham rata-rata memuat 65,62 karakter dan 0,30 digit. Itulah alasan menguji ciri gaya di samping TF-IDF. Sepuluh ciri mencakup panjang karakter, jumlah kata, rasio huruf kapital terhadap huruf, jumlah dan rasio digit terhadap karakter, jumlah token campuran, indikator URL, indikator mata uang atau persen, jumlah tanda seru dan jumlah tanda tanya. [Statistik tiap ciri](../results/tables/02_eda_train.csv).

## Cara membuat tantangan ejaan

Dua versi dibuat langsung dari setiap SMS asli. Samaran ringan menargetkan o/i/e/a/s menjadi 0/1/3/4/5. Setiap kata alfabetis minimal empat huruf dengan huruf sasaran berpeluang 30% dipilih untuk satu penggantian. Samaran sedang menambahkan t menjadi 7, menaikkan peluang ke 60% dan mengganti satu atau dua huruf jika tersedia. Jika undian kosong, pilih satu kata yang memenuhi syarat. Pesan tanpa kata sasaran tetap dihitung. Pada test sedang, 9.941 SMS berubah, termasuk seluruh 3.845 spam. Sebanyak 91 ham tetap sama.

Normalisasi mencoba membalik pemetaan pada token campuran dengan minimal dua huruf, minimal 40% huruf dan semua digit dikenali. Angka murni, waktu, URL, surel, ordinal dan satuan umum dilindungi. Kode campuran masih bisa salah dibaca. Generator dan normalisasi berbagi pemetaan sehingga hasil hanya mendukung ketahanan terhadap skenario ini. Spam dunia nyata, bahasa lain, sisipan simbol dan perubahan makna perlu pengujian lain.
