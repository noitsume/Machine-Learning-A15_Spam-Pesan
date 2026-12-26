# A15 · Pertanyaan dan aturan keputusan

**Apa pengaruh normalisasi huruf–angka dan ciri leksikal terhadap kemampuan LinearSVC, Logistic Regression dan LightGBM mengenali spam SMS?**

1. Dengan fitur dan pembagian yang sama, model mana yang paling baik pada pesan asli?
2. Seberapa banyak keputusan berubah ketika ejaan SMS yang sama diganggu? Apakah normalisasi dan sepuluh ciri leksikal membantu atau justru menambah kesalahan?
3. Blok fitur apa yang paling berpengaruh pada model akhir? Pesan apa yang salah diblokir atau lolos?

## Pertanyaan pembuka dari UTS

Apakah akurasi validasi 99,02% berarti sebuah SMS pasti mendapat keputusan yang sama setelah ejaannya diubah? [Notebook 01](../notebooks/01_data_understanding.ipynb) menguji seluruh contoh lama dengan [model UTS asli](../data/external/README.md). Perubahan keputusan pada satu pasangan memotivasi uji berlabel yang lebih luas. SVM lama hanya menjadi acuan historis.

## Eksperimen utama pada pesan asli

**Tahap 1 · Fitur bersama.** Semua model dilatih ulang. F0 memakai TF-IDF kata 1–2 dan karakter 3–5. F1 menormalkan campuran huruf–angka sebelum TF-IDF. F2 menambahkan sepuluh ciri gaya dari teks sebelum normalisasi, dengan penskalaan MaxAbs berdasarkan train. Ini membuat F2 peka terhadap jumlah digit, tanda baca dan token campuran yang dapat berubah karena gangguan.

Kedua cabang TF-IDF memakai minimal dua dokumen, frekuensi lokal `1 + ln(tf)` untuk hitungan positif, IDF dengan smoothing dan normalisasi L2. Batas bersama ialah 10.000 fitur kata dan 15.000 fitur karakter agar muat di CPU laptop. SVM historis menggunakan batas 30.000 dan 50.000. Perbandingan ini melatih ulang keluarga algoritma UTS dengan protokol baru.

LinearSVC dan Logistic Regression mulai pada C=1. Batas awal LightGBM adalah 31 daun. Pada UTS, Logistic Regression hanya memakai kata. Pada UAS, model ini memakai fitur yang sama dengan kedua kandidat lain. Pilih F0, F1 atau F2 dengan rata-rata Macro-F1 validasi asli tertinggi dari ketiga algoritma. Jika seri ambil fitur paling sederhana. Satu pilihan bersama menjaga kesetaraan input. Hasil ini tidak mengklaim bahwa pilihan tersebut optimal untuk setiap algoritma.

**Tahap 2 · Grid kecil.** Tiga nilai per algoritma dikalikan tiga fold berkelompok pada train menghasilkan 27 pelatihan saat tuning. Fitur dipelajari ulang pada dua fold dan dibagikan ke seluruh kandidat, lalu dinilai pada fold tersisa. Pilih rata-rata Macro-F1 tertinggi per algoritma. Jika seri ambil entri pertama.

| Kandidat | Grid | Arti |
| --- | --- | --- |
| LinearSVC | C 1, 0,25 dan 4 | C lebih besar memberi penalti lebih besar pada pelanggaran batas keputusan |
| Logistic Regression | C 1, 0,25 dan 4 | C lebih kecil memperkuat regularisasi L2. Solver lbfgs, maksimum 1.000 iterasi |
| LightGBM | 31, 15 dan 63 daun maksimum | Batas kerumitan satu pohon |

LightGBM memakai 100 pohon, laju belajar 0,12, minimal 30 contoh per daun, 31 bin maksimum dan 15% fitur per pohon. Ini pilihan anggaran komputasi tetap. Detail di [konfigurasi](../reproducibility/experiment_config.json). Jumlah pilihan sama, ruang parameter dan biaya pelatihan setiap algoritma berbeda.

**Tahap 3 · Pilih model.** Setelah tuning, latih ulang tiga kandidat pada seluruh train, lalu pilih Macro-F1 validasi asli tertinggi pada konfigurasi fitur bersama. Jika seri, pilih FP paling sedikit lalu nama model menurut alfabet. Validasi ikut memilih fitur dan model sehingga skornya dapat optimistis. Notebook 08 menyimpan pipeline akhir dan kontrol untuk semua F sebelum evaluasi. Tidak ada augmentasi, pencarian ambang, kalibrasi ataupun perubahan keputusan dari angka test.

**Tahap 4 · Uji utama.** Evaluasi ketiga kandidat pada 10.032 SMS asli dengan konfigurasi fitur yang dipilih. Gunakan label keluaran `predict`. Periksa dua subset menurut [indikasi ejaan](dataset_description.md). Analisis kesalahan dan permutation importance pada data asli.

## Eksperimen pendukung pada salinan

Pilih token alfabetis ASCII minimal empat huruf yang memiliki huruf sasaran dan pasangan huruf tengah bersebelahan yang berbeda. Abaikan URL web dan email yang dikenali. Setiap kata yang memenuhi syarat dipilih dengan peluang 60%. Jika tak ada yang terpilih padahal tersedia, pilih satu. Empat kondisi memakai posisi kata yang sama pada satu ID dan seed.

| Kondisi | Perubahan per kata sasaran |
| --- | --- |
| digit | Ganti satu huruf o, i, e, a, s atau t menjadi 0, 1, 3, 4, 5 atau 7 |
| swap | Tukar dua huruf tengah bersebelahan tanpa mengubah awal dan akhir kata |
| dot | Sisipkan satu titik di dalam kata |
| mixed | Untuk tiap kata pilih acak salah satu perubahan di atas. Sebuah SMS bisa berisi beberapa jenis sekaligus |

Satu pemanggilan generator menghasilkan teks untuk arsip UTS dan semua kandidat UAS. Hanya ketiga kandidat UAS dibandingkan untuk seleksi. Semua versi dibuat langsung dari sumber. Tiga seed menghasilkan tiga pengulangan pada ID yang sama. Seluruh 10.032 ID dihitung, termasuk pesan yang tidak memenuhi syarat. CSV per seed mencatat pula akurasi pada ID yang benar-benar berubah. Angka rata-rata FP dan FN dapat berupa pecahan karena dirata-ratakan dari tiga pengulangan.

Kontrol F0 → F1 mengukur efek penambahan normalisasi. F1 → F2 mengukur efek penambahan fitur leksikal. Parameter terpilih tiap algoritma ditahan tetap dan setiap konfigurasi dilatih pada ID asli yang sama. Pengaruh ini berlaku pada anggaran parameter tersebut. Skenario digit sengaja memakai kamus yang diketahui normalisasi. Gangguan lain menguji batasnya. Ketiga jenis gangguan tidak diasumsikan sama sulit. Label warisan belum diperiksa manusia untuk setiap pesan, sehingga hasil tidak menjamin ketahanan pada spam dunia nyata.
