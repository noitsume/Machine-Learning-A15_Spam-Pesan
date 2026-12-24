# Data Eksternal (`data/external/`)

Proyek **IF2116-ML-Project-A15** tidak menggunakan dataset eksternal tambahan selain **Super SMS Dataset** (`data/raw/super_sms_dataset.csv`).

Direktori ini dipertahankan sesuai struktur repositori baku mata kuliah dan menyimpan catatan referensi numerik historis dari **UTS Milestone 1** (`UTS-IF-A-Pagi-A15-Spam-Pesan-main/hasil/evaluasi/hasil_validasi.csv`):

| Model (UTS Milestone 1) | CV Macro-F1 (mean ± std) | Val Macro-F1 | Val Accuracy | Precision Spam | Recall Spam | FP Rate Ham | Detik Fit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (TF-IDF kata 1–2) | 0,9820 ± 0,0013 | 0,9798 | 0,9808 | 0,9861 | 0,9647 | 0,0088 | 1,88 |
| Linear SVM (TF-IDF kata 1–2 + karakter 3–5) | 0,9909 ± 0,0014 | 0,9897 | 0,9902 | 0,9925 | 0,9823 | 0,0048 | 9,82 |

*Catatan: Kedua model di atas tidak dipakai sebagai kandidat final UAS, melainkan dicatat sebagai referensi perbandingan historis M1.*
