# A15 · Dari sumber ke tiga bagian data

CSV [Super SMS Dataset](https://github.com/smspamresearch/spstudy/blob/a0889f36fb59e23a7f853a6932485d93d18b8afc/Data/super_sms_dataset.csv) dibaca dalam cp1252. Kolom `SMSes` berisi pesan. Kolom `Labels` memakai 0 untuk ham dan 1 untuk spam. Satu ID mengacu ke posisi baris mulai dari nol.

## Mempertanggungjawabkan seluruh ID

**Tabel 1. Audit 67.010 baris.** Pemrosesan awal mengikuti UTS, lalu pemeriksaan baru mencegah teks yang tadinya berbeda menjadi identik setelah normalisasi.

| Langkah | Dikeluarkan | Tersisa | Alasan |
| --- | ---: | ---: | --- |
| CSV mentah | 0 | 67.010 | 40.830 ham, 26.178 spam dan 2 label tidak valid |
| Pembersihan | 116 | 66.894 | 95 duplikat, 19 masalah decoding, 1 teks kosong, 1 label tidak valid sebagai alasan akhir |
| Karantina pola | 606 | 66.288 | 544 train dan 62 validasi berbagi pola lintas bagian |
| Karantina normalisasi | 3 | **66.285** | ID train 10301 cocok dengan validasi 12231. ID 38264 dan 60428 cocok dengan test 8524 |

Alasan pembersihan dapat tumpang tindih. Satu ID dicatat sekali dalam [audit](../data/processed/baris_dikeluarkan.csv). Normalisasi Unicode NFKC dan perapian spasi mendahului pemeriksaan duplikat dan konflik label setelah casefold. Kunci pola menyamakan URL dan email lalu membuang angka dan karakter di luar a–z. Kunci ini hanya dipakai untuk membagi data. Saat pola melintasi bagian, prioritasnya test, validasi, lalu train. Pemeriksaan kedua memakai normalisasi huruf–angka dan huruf kecil. [Kode](../src/data_preprocessing.py) tidak melihat prediksi saat melakukan karantina.

**Tabel 2. Pembagian final.** Seluruh SMS test UTS dipertahankan. Pengurangan tiga ID terjadi di train saja.

| Bagian | Ham | Spam | Total | Kegunaan |
| --- | ---: | ---: | ---: | --- |
| Train | 28.181 | 18.117 | 46.298 | EDA, CV dan pelatihan |
| Validasi | 6.049 | 3.906 | 9.955 | Konfigurasi fitur dan model akhir pada ejaan asli |
| Test | 6.187 | 3.845 | 10.032 | Evaluasi utama dan uji berpasangan tambahan |

Kesamaan makna antar-SMS masih mungkin terjadi. Test telah dinilai pada iterasi lama sehingga hasilnya adalah evaluasi ulang, dengan potensi bias bila keputusan desain dipengaruhi pengalaman sebelumnya.

## Mengapa menguji gaya penulisan?

![Gambar 1. Jumlah SMS dan panjang pesan pada train](../results/figures/01_eda.png)

Pada train, panjang rata-rata spam mencapai 142,33 karakter dengan 2,64 digit. Ham rata-rata memuat 65,62 karakter dengan 0,30 digit. [Statistik lengkap](../results/tables/02_eda_train.csv) memotivasi sepuluh ciri tambahan. Ciri itu meliputi panjang karakter, jumlah kata, rasio kapital terhadap huruf, banyak digit dan rasionya terhadap karakter, banyak token campuran, indikator URL, indikator mata uang atau persen, jumlah tanda seru serta tanda tanya.

## Indikasi bentuk ejaan pada pesan asli

[Aturan indikator](../src/robustness.py) tidak memakai label dan tidak mengubah teks yang masuk ke model. Untuk pemeriksaan bentuk saja, URL web dan email diabaikan. Tandai SMS bila ditemukan setidaknya satu dari berikut.

- Token campuran yang akan diubah oleh normalisasi angka dan huruf. Token harus mengandung minimal dua huruf, minimal 40% huruf dan hanya digit yang dikenali. Angka murni, ordinal serta satuan umum dilindungi.
- Setidaknya tiga huruf tunggal dipisahkan titik, bintang, garis bawah atau tanda hubung.
- Setidaknya tiga huruf tunggal dipisahkan spasi.

Terdapat 2.118 baris berindikasi dari 67.010 baris mentah. [Penanda test](../results/evaluation/original_flags.csv) mencakup 303 dari 10.032 pesan, yaitu 233 spam dan 70 ham. Kelompok sisanya memuat 3.612 spam dan 6.117 ham. Kategori penanda dapat tumpang tindih. Angka tersebut adalah hitungan pola otomatis. Kode produk dan singkatan dapat terjaring, sedangkan salah ketik bisa luput. Proporsi spam kedua kelompok berbeda, sehingga selisih akurasi kedua subset tidak membuktikan dampak penyamaran.
