# Mengapa LightGBM lebih akurat ketika titik disisipkan?

**Jawaban singkat untuk presentasi**

> Titik memecah sebagian kata yang dipakai model. Sebelum kami menambah sepuluh ciri gaya tulisan, SVM masih lebih akurat. Setelah penambahan itu, kesalahan LightGBM turun dari rata-rata 125,3 menjadi 80 per pengulangan. Kesalahan SVM turun dari 107 menjadi 101. Tujuh ciri gaya sama sekali tidak berubah saat titik masuk. Kami juga mengembalikan hanya fitur kata pada model yang sudah dilatih. Selisih kegagalan baru antara SVM dan LightGBM menyusut dari 82 menjadi 5 kejadian. Jadi, keunggulan ini terkait dengan bagaimana kedua model memakai fitur yang tersedia saat kata terpecah.

[Notebook 09, Tabel 16–19](../../../notebooks/09_final_model_evaluation.ipynb) · [Kode diagnosis](../../../src/dot_diagnostics.py) · [Laporan, halaman 9–12](../../../reports/final_report/Laporan_UAS_IF2116_A15.pdf)

## 1. Apa sebenarnya yang dimenangkan LightGBM?

Setiap model menerima 10.032 ID dan salinan yang sama untuk setiap seed. Akurasi rata-rata LightGBM 99,20% dan SVM 98,99%. Pada seed 1042, ada 56 SMS yang hanya benar pada LightGBM dan 30 SMS yang hanya benar pada SVM. Selisih bersihnya 26. Dua seed lainnya menghasilkan 14 dan 23. Rata-rata (26 + 14 + 23) / 3 = **21 prediksi benar tambahan** per pengulangan. LightGBM menangkap 29,3 spam lebih banyak dengan konsekuensi 8,3 ham tambahan salah blokir. Lihat [pasangan per seed](../paired_comparison.csv) dan [matriks kesalahan](../stress_by_seed.csv).

SVM tetap model final berdasarkan [Macro-F1 validasi asli](../../../experiments/model_comparison/ranking.csv). Diagnosis dilakukan setelah evaluasi. Hasilnya tidak dipakai untuk memilih fitur, parameter, ambang ataupun pemenang.

## 2. Bagaimana memisahkan pengaruh fitur dan respons model?

- **Latih ulang dengan fitur berbeda.** Pada [kontrol F1 dan F2](../stress_mean.csv), pengaturan tiap algoritma tetap mengikuti parameter terpilih di F2. Keduanya memakai TF-IDF setelah normalisasi. F2 juga membaca 10 ciri leksikal dari teks sebelum normalisasi. Angka 125,3 dan 80 adalah FN + FP, dirata-ratakan atas tiga seed untuk LightGBM. Peringkat berbalik antara F1 dan F2. Pelatihan ulang tetap dapat mengubah seluruh bobot dan pohon.
- **Periksa yang berubah.** Rata-rata 64,04% fitur kata dan 83,00% fitur karakter yang semula aktif masih aktif pada SMS yang sama. Bobotnya dapat berubah. Tujuh ciri leksikal tetap sama, termasuk jumlah kata berbasis spasi dan jumlah digit. Jumlah karakter, rasio digit dan indikator URL dapat berubah. [Perubahan per fitur](changed_features.csv).
- **Acak ciri leksikal pada model F2 yang tetap.** Jika sepuluh nilai dipindahkan bersama ke SMS lain dengan urutan acak yang sama untuk kedua model, kesalahan bertambah rata-rata 700,7 untuk LightGBM dan 100,7 untuk SVM. Ini menunjukkan ketergantungan pada kesesuaian ciri gaya dengan isi SMS. Pengacakan dapat membuat kombinasi tidak alami. Tambahan kesalahan tidak bisa langsung diartikan sebagai jumlah SMS yang diselamatkan fitur itu. [Pengacakan per kolom dan seluruh blok](lexical_shuffle.csv).
- **Kembalikan satu bagian masukan.** Kami memakai 3.792 spam yang dikenali kedua model sebelum diberi titik. Ini menyamakan titik awal dan memisahkan kegagalan baru dari kesalahan lama. Setiap ID diuji tiga kali sehingga ada 11.376 pasangan ID dan seed. Seluruh 10.032 ID tetap masuk ke akurasi utama.

**Tabel 1. Kejadian spam yang menjadi lolos pada kelompok awal yang sama.** Huruf A berarti nilai asli dan D berarti nilai dari SMS bertitik. Urutan tiga huruf selalu kata, karakter, leksikal. Hitungan dijumlahkan untuk tiga seed. Selisih positif berarti lebih banyak kegagalan pada SVM.

| Masukan | Uji | SVM | LightGBM | Selisih |
| --- | --- | ---: | ---: | ---: |
| DDD | Semua bertitik | 141 | 59 | 82 |
| ADD | Pulihkan kata saja | 40 | 35 | 5 |
| DAD | Pulihkan karakter saja | 33 | 8 | 25 |
| DDA | Pulihkan ciri leksikal saja | 142 | 63 | 79 |
| AAA | Semua asli | 0 | 0 | 0 |

Memulihkan kata saja paling memperkecil **selisih**. Memulihkan karakter saja menyisakan **jumlah kegagalan paling sedikit pada masing-masing model** di antara tiga uji satu blok. Keduanya menjawab pertanyaan berbeda. Selisih 82 itu terbatas pada kelompok spam semula tertangkap. Angka 21 di atas adalah rata-rata per seed yang juga memperhitungkan ham dan spam lain.

Untuk memeriksa ADD, SVM kembali menangkap 103 dari 141 kejadian tetapi kehilangan dua yang lain, sehingga tersisa 40. Pada LightGBM perhitungannya 59 − 25 + 1 = 35. Uji blok yang berbeda dapat menyelamatkan ID yang sama. Efeknya tidak boleh dijumlahkan. Lihat [semua delapan kombinasi](block_inputs.csv), [jumlah yang pulih](recovered.csv) dan [ID yang gagal pada setidaknya satu model saat DDD](common_losses.csv).

## 3. Bagaimana satu keputusan bisa berbalik?

**ID 25801, seed 1042, label spam.** SMS asli berbunyi “The account may be suspend Click for detail”. Salinannya berbunyi “The ac.count may be suspen.d Click for de.tail”. Kedua model memakai ambang skor nol. Besar skor hanya dapat dibandingkan di dalam model yang sama.

1. **SVM.** Skor = intersep + jumlah hasil kali bobot dan nilai fitur. Kontribusi kata berubah dari +0,49399 ke +0,06670 dan karakter dari +1,50999 ke +1,33274. Ciri leksikal hanya berubah dari +0,05205 ke +0,05392. Dengan intersep −1,47429, skor turun dari +0,58174 ke −0,02094. Kata `detail` kehilangan kontribusi +0,13235. Token `de` yang baru menyumbang −0,13564. Saat hanya nilai `de` dikembalikan ke nol, skor menjadi +0,11470 dan keputusan kembali spam. [Hasil kali per fitur](svm_terms.csv).
2. **LightGBM.** Setiap pohon menguji ambang fitur hingga mencapai satu daun. Jumlah 88 daun yang tetap adalah +0,52021. Dua belas pohon berganti daun, dengan jumlah baru −0,48697. Skor akhir +0,03324 masih berada di sisi spam. Potongan `.co` di `ac.count` bernilai 0,09422. Nilai ini melewati ambang 0,03442 pada pohon 36 dan 60 serta 0,04283 pada pohon 83 dan 89, dihitung mulai dari nol. Saat hanya nilai `.co` dikembalikan ke nol, skor turun ke −0,48661 dan keputusan menjadi ham. [Jejak tiap pohon](tree_paths.csv).
3. **Uji batas penjelasan.** Pengembalian nilai `.co` di semua pesan hanya menambah satu kegagalan LightGBM di kelompok awal tersebut. Potongan itu menentukan keputusan ID 25801, tetapi tidak menjelaskan selisih keseluruhan. Pada ID 14044, `sale` menjadi `s.ale` dan LightGBM justru salah. SVM masih benar. Kedua contoh dipilih setelah melihat hasil untuk menunjukkan dua arah kesalahan.

[Skor kedua contoh](cases.csv) · [Pemulihan per contoh](restore_cases.csv) · [Hasil pemulihan pada seluruh test](restore_components.csv). Pemulihan mengembalikan nilai vektor tertentu ke nilai aslinya dan membiarkan koordinat lain tetap, tanpa normalisasi ulang. Kombinasi ini berguna untuk menelusuri keputusan, tetapi bisa berbeda dari vektor suatu SMS nyata.

**Batas kesimpulan.** Penyisipan titik dibuat oleh generator kelompok. Normalisasi angka tidak menyatukan kata bertitik. Label diwariskan dari SMS awal dan variasi belum diperiksa satu per satu oleh manusia. Ketiga seed memakai ID yang sama. Test pernah diperiksa pada versi terdahulu. Untuk menyimpulkan ketahanan terhadap cara penyamaran orang lain, diperlukan SMS baru yang dikumpulkan secara independen.
