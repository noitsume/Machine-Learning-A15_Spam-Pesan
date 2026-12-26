# Data A15

| Lokasi | Isi |
| --- | --- |
| [raw](raw/) | Super SMS Dataset dan pembagian awal yang dipakai UTS. Dua CSV ini diperiksa dengan SHA-256. |
| [processed](processed/) | Satu manifest final dan tiga daftar ID yang dikeluarkan. Seluruhnya dibuat ulang oleh notebook 01. |
| [external](external/) | Model SVM asli UTS, parameter, ID bagian data, prediksi validasi dan tujuh contoh manual untuk verifikasi. |

`id_baris` adalah posisi data mulai dari nol sebelum pembersihan. Label 0 adalah ham dan 1 spam. ID tidak dinomori ulang. Gunakan `keep_default_na=False` saat membaca teks dan kunci pola.

[Audit ID](processed/baris_dikeluarkan.csv) · [Pola lintas bagian](processed/pola_lintas_split_dikeluarkan.csv) · [Irisan akibat normalisasi](processed/karantina_normalisasi.csv) · [Manifest](processed/pembagian_data.csv)

Gangguan sintetis tidak masuk train atau validasi dan tidak menimpa CSV. Fungsi [variants](../src/robustness.py) membangkitkannya dari satu SMS, ID dan seed. [Checksum tiap kondisi](../results/evaluation/stress_inputs.csv) dan [prediksi per SMS](../results/evaluation/stress_predictions.csv) tersedia untuk pemeriksaan. Dataset berisi pesan yang bisa memuat URL, nomor atau data pribadi. Perlakukan tautan sebagai teks pasif dan pilih contoh tanpa informasi pribadi saat presentasi.
