# Dokumentasi Folder `data/`

Folder ini memisahkan data mentah, hasil pengolahan, dan catatan data eksternal:

| Subfolder | Isi |
| :--- | :--- |
| `data/raw/` | `super_sms_dataset.csv` (`67.010` baris mentah, SHA-256 `ba825b468b59fb229cc56c15a6c2d14d593a88051d54ea2f402166bf2ab894d3`) dan `pembagian_awal.csv` (salinan utuh dari UTS Milestone 1). |
| `data/processed/` | Dihasilkan otomatis oleh `notebooks/03_preprocessing.ipynb`: `pembagian_data.csv` (identik 100% dengan UTS), `baris_dikeluarkan.csv`, `pola_lintas_split_dikeluarkan.csv`, `evasion_validation_pairs.csv`, dan `evasion_test_pairs.csv`. |
| `data/external/` | Proyek ini tidak menggunakan dataset eksternal tambahan; berisi `README.md` catatan referensi hasil UTS Milestone 1. |

> **Perhatian:** Jangan membuka lalu menyimpan ulang `data/raw/super_sms_dataset.csv` melalui Excel atau spreadsheet lain karena dapat mengubah encoding (`cp1252`) atau akhir baris dan membuat pemeriksaan SHA-256 gagal. Berkas `.gitattributes` sudah menjaga agar file `*.csv` tidak dikonversi oleh Git.
