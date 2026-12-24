# Data A15

| Lokasi | Isi dan asal |
| --- | --- |
| [raw](raw/) | Super SMS Dataset dan `pembagian_awal.csv` dari UTS. Keduanya diperiksa memakai SHA-256. |
| [processed](processed/) | Manifest final, alasan pengeluaran baris, karantina dan pasangan asli–ringan–sedang dari notebook 01, 03 dan 09. |
| [external](external/) | Dua pipeline UTS dan arsip prediksi validasi. Hanya untuk pembanding. |

Gunakan `id_baris` untuk mencocokkan teks, label dan prediksi. ID tetap mengacu pada posisi baris mentah, sehingga setelah pembersihan ada nomor yang terlewat. Label 0 berarti ham dan 1 berarti spam. Saat membaca pasangan dan kunci kelompok, gunakan `keep_default_na=False` agar teks seperti NA tidak dianggap kosong.

[Prosedur pembersihan](../docs/dataset_description.md) · [Kode dan hash](../src/data_preprocessing.py) · [Prediksi akhir](../results/evaluation/test_predictions.csv)

SMS di dataset bisa memuat nomor, tautan atau teks berbahaya. Gunakan sebagai teks pasif. Untuk presentasi, pilih cuplikan tanpa identitas pribadi dan jangan buka tautan dalam pesan.
