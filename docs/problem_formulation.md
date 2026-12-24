# Problem Formulation — IF2116-ML-Project-A15

## 1. Latar Belakang Masalah
SMS masih menjadi saluran utama untuk kode OTP, informasi perbankan, notifikasi layanan, sekaligus sasaran empuk serangan *SMS spam* dan *phishing*. Penyaring spam berbasis kata kunci sederhana rentan gagal menghadapi dua tantangan nyata:
1. **Pergeseran gaya bahasa dan penyamaran ejaan (*evasion / leetspeak*):** pengirim spam menyamarkan huruf dengan angka (misalnya `Discount → D1scount`, `product → pr0duct`, `today → t0day`) agar lolos dari filter teks berbasis token kata.
2. **Asimetri biaya kesalahan (*cost-sensitive*):** salah memblokir SMS sah (*False Positive* pada `Ham`, misalnya OTP atau pesan penting) jauh lebih merugikan bagi pengguna dibandingkan membiarkan satu SMS promosi masuk (*False Negative* pada `Spam`).

Pada **UTS Milestone 1**, Kelompok A15 telah membangun pondasi dataset anti-leakage (**Super SMS Dataset**) dan membandingkan `Logistic Regression` (TF-IDF kata) dengan `Linear SVM` (TF-IDF kata + karakter). Namun, pada tahap UTS terdapat tiga keterbatasan yang belum diselesaikan:
- Perbandingan mengubah model **sekaligus** fitur sehingga kontribusi algoritma belum terisolasi.
- Uji ketahanan ejaan samaran (*evasion*) baru berupa 7 kalimat manual.
- Evaluasi belum mencakup kalibrasi probabilitas, analisis *threshold* berbasis biaya, tuning hyperparameter sistematis, interpretasi model (XAI), serta evaluasi final pada `10.032` SMS *test set*.

## 2. Tujuan Proyek UAS
Membangun dan mengevaluasi secara ketat pipeline klasifikasi biner SMS (`0 = Ham`, `1 = Spam`) berbasis **classical machine learning** di luar metode UTS (`Logistic Regression` dan `Linear SVM`) yang:
- Transparan dan dapat ditelusuri sepenuhnya (*dari mana dan bagaimana setiap angka diperoleh*),
- Bebas *data leakage* (mempertahankan split anti-leakage identik UTS; `test` hanya dievaluasi 1 kali di tahap akhir),
- Tahan terhadap penyamaran ejaan (*leetspeak*) tanpa merusak angka bermakna (seperti `40%`, `6:15`, `£500`),
- Terkalibrasi probabilitasnya dan memiliki *decision threshold* berbasis biaya (*cost-sensitive*), serta
- Dapat dijelaskan secara global maupun lokal (XAI: *TreeSHAP* & *Permutation Importance*).

## 3. Pertanyaan Penelitian / Proyek
1. **RQ1 — Perbandingan Algoritma Terkontrol:** Pada representasi fitur yang sama persis (`TF-IDF kata 1–2 + karakter 3–5`), bagaimana perbandingan performa, stabilitas antar-fold (`mean ± std`), kalibrasi, dan efisiensi antara dua paradigma *classical ML* yang kontras: **`ComplementNB`** (probabilistik generatif) vs **`LightGBM`** (non-linear *gradient boosted trees*)?
2. **RQ2 — Dampak Rekayasa Fitur & Ketahanan Evasion:** Seberapa besar kontribusi penambahan **10 fitur leksikal Regex** dan **normalisasi leetspeak terjaga (*context-aware*)** terhadap kinerja *clean* maupun ketahanan *evasion* (*Flip Rate `Spam → Ham`*)?
3. **RQ3 — Kalibrasi, Threshold Biaya, & Interpretabilitas:** Apakah kalibrasi probabilitas dan penyesuaian *threshold* berbasis biaya (`FP Ham = 3, FN Spam = 1`) menekan *Expected Cost* secara terukur, fitur apa yang paling menentukan keputusan model final, dan pada pola pesan apa model masih keliru pada `10.032` SMS *test*?
