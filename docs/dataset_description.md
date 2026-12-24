# Dataset Description — Super SMS Dataset

## 1. Identitas & Sumber Data
- **Nama dataset:** Super SMS Dataset
- **Peneliti & publikasi:** Salman, M., Ikram, M., & Kaafar, M. A. (2024). *Investigating Evasive Techniques in SMS Spam Filtering: A Comparative Analysis of Machine Learning Models*. **IEEE Access**, 12, 24306–24324. DOI: [`10.1109/ACCESS.2024.3364671`](https://doi.org/10.1109/ACCESS.2024.3364671).
- **Repository sumber:** [`smspamresearch/spstudy`](https://github.com/smspamresearch/spstudy), berkas `Data/super_sms_dataset.csv` pada commit `a0889f3`.
- **SHA-256 arsip lokal (`data/raw/super_sms_dataset.csv`):**
  `ba825b468b59fb229cc56c15a6c2d14d593a88051d54ea2f402166bf2ab894d3`

## 2. Karakteristik Dasar
- **Jumlah baris mentah:** `67.010` baris (`40.830` Ham, `26.178` Spam, `2` baris label kosong/tidak valid).
- **Kolom mentah:**
  - `SMSes` (`string`, dibaca dengan encoding `cp1252`): isi teks SMS.
  - `Labels` (`string` → `int`): `0 = Ham` (SMS biasa), `1 = Spam`.
- **Unit observasi:** satu pesan SMS.

## 3. Pembersihan Data & Pembagian Anti-Leakage
Pembersihan awal menggunakan `bersihkan()` (normalisasi Unicode NFKC + merapikan spasi, tetap mempertahankan angka dan tanda baca) mengeluarkan `116` baris bermasalah (label tidak valid, teks kosong, karakter rusak decoding, label bertentangan, dan duplikat teks normalisasi).

Selanjutnya, `kunci_kelompok()` menyeragamkan URL/email dan menghapus angka/tanda baca untuk mendeteksi template pesan berulang. Sebanyak `606` baris yang polanya muncul lintas split dikarantina agar tidak ada kebocoran pola antara `train`, `validation`, dan `test`.

| Split | Jumlah SMS | Ham (`0`) | Spam (`1`) | Proporsi Spam | Peran dalam Eksperimen |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `train` | `46.301` | `28.181` | `18.120` | `39,14%` | EDA, 3-fold `StratifiedGroupKFold`, pelatihan, feature selection, tuning Optuna, kalibrasi OOF |
| `validation` | `9.955` | `6.049` | `3.906` | `39,24%` | Perbandingan kandidat, ablation, stress-test evasion, evaluasi kalibrasi, pemilihan threshold & model final |
| `test` | `10.032` | `6.187` | `3.845` | `38,33%` | **Disisihkan ketat** — hanya dievaluasi **1 kali** di `notebooks/09_final_model_evaluation.ipynb` |
| **Total bersih** | **`66.288`** | **`40.417`** | **`25.871`** | **`39,03%`** | Identik 100% dengan UTS Milestone 1 |
