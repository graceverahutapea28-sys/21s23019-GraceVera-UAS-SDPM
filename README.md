# UAS Sains Data dan Pembelajaran Mesin - Proyek Lengkap

**Nama:** Grace Vera Hutapea  
**NIM:** 21S23019  
**Mata kuliah:** 21S4104 Sains Data dan Pembelajaran Mesin  
**Tahun akademik:** 2026/2027

## Judul proyek
**Peramalan Produk Domestik Bruto Riil Amerika Serikat Menggunakan Machine Learning dan Deep Learning untuk Mendukung Perencanaan Bisnis**

**Jalur:** B - Digital/Jasa (analitik dan business intelligence makroekonomi).  
**Jenis masalah:** time-series forecasting / regresi satu kuartal ke depan.  
**Dataset:** US Macroeconomic Data dari `statsmodels.datasets.macrodata`, data kuartalan 1959Q1–2009Q3, 203 observasi, 14 variabel, public domain. Sumber resmi dan definisi variabel: https://www.statsmodels.org/stable/datasets/generated/macrodata.html.

> **Catatan pemilihan dataset:** rancangan awal memakai UCI Bike Sharing, tetapi file dataset tidak dapat diunduh dari lingkungan eksekusi. Untuk menghindari data buatan, proyek final memakai dataset makroekonomi public domain yang memang tersedia pada instalasi Statsmodels. Dataset dan batasannya dijelaskan secara konsisten pada laporan.

## Hasil pengujian akhir
Split data dibuat kronologis 70% train, 15% validation, dan 15% test setelah pembentukan window 4 kuartal. Jumlah sampel supervised: 199 (139 train, 29 validation, 31 test). Test set 2002Q1–2009Q3.

| Model | MAE | RMSE | R² | Relative MAE |
|---|---:|---:|---:|---:|
| Random Forest | 1,478.80 | 1,590.26 | -5.489 | 11.75% |
| MLP/ANN | 236.40 | 256.95 | 0.831 | 1.88% |
| LSTM | 1,245.49 | 1,317.24 | -3.452 | 9.90% |
| GRU | 933.29 | 1,011.79 | -1.627 | 7.42% |

Konfigurasi MLP/ANN dipilih berdasarkan validation MAE; pada evaluasi test, MLP/ANN juga memperoleh MAE terendah dan menjadi model dengan performa level terbaik pada split ini: **MLP/ANN**, dengan MAE 236.40, RMSE 256.95, R² 0.831, relative MAE 1.88%, dan bias -200.90. Directional accuracy MLP pada test hanya 22.6% (7 dari 31 kuartal), sehingga kemampuan memprediksi level lebih baik daripada arah perubahan. Model hanya benchmark historis dan **tidak boleh dipakai untuk membuat proyeksi ekonomi 2026/2027** karena dataset berakhir pada 2009Q3.

## Isi paket

| No. | Artefak | File/lokasi | Status |
|---:|---|---|---|
| 1 | Notebook utama | `notebooks/UAS_SDPM_Macrodata.ipynb` | Notebook eksekusi berisi data, EDA, pipeline, eksperimen, evaluasi, dan output. |
| 2 | Kode Python | `src/complete_experiment.py` | Pipeline lengkap dan reproducible. |
| 3 | Laporan PDF | `report/Laporan_Proyek_SDPM.pdf` | Berisi hasil aktual, tabel, grafik, keterbatasan, dan referensi. |
| 4 | Google Colab | `colab/PANDUAN_COLAB.md` | Notebook siap diunggah; URL share perlu dibuat dari akun Google pemilik. |
| 5 | Video demonstrasi | Tidak disertakan | Dikerjakan sendiri oleh mahasiswa. |
| 6 | Repository GitHub | Struktur direktori proyek ini + `GITHUB_PUBLISH.md` | Git-ready; URL remote perlu dibuat pada akun GitHub pemilik. |
| 7 | Dashboard/workbook | `dashboard/Dashboard_UAS_SDPM.xlsx` | Terisi data model, metrik, eksperimen, KPI, dan grafik. |
| 8 | Slide presentasi | `presentation/Presentasi_UAS_SDPM.pptx` | 12 slide berisi data, metode, hasil, keputusan, dan risiko. |
| 9 | Dokumentasi teknis | `docs/` + `requirements.txt` | Data dictionary, environment, reproduksi, threat model, model card. |
| 10 | Artefak model | `models/` | Checkpoint RF, MLP, LSTM, GRU, dan scaler. |
| 11 | Draft LinkedIn | `portfolio/Draft_LinkedIn.md` | Draft dengan hasil metrik dan batasan. |

## Reproduksi

1. Gunakan Python 3.10+.
2. Instal dependensi: `pip install -r requirements.txt`.
3. Dari root repository jalankan: `python src/complete_experiment.py`.
4. Notebook dapat dijalankan berurutan dari awal sampai akhir.
5. Pipeline menggunakan seed 42 dan menyimpan metrik ke `outputs/metrics/`, model ke `models/`, eksperimen ke `experiments/`, dan grafik ke `outputs/figures/`.

## Sumber data dan lisensi

Dataset berasal dari Statsmodels dan didokumentasikan sebagai US Macroeconomic Data 1959Q1–2009Q3. Dokumentasi menyebut 203 observasi, 14 variabel, serta sumber FRED dan BLS; dataset berstatus public domain. File CSV yang digunakan disertakan pada `data/macrodata.csv` dan diturunkan langsung dari objek dataset Statsmodels yang dipakai saat eksekusi. Sumber: https://www.statsmodels.org/stable/datasets/generated/macrodata.html.

## Pengungkapan penggunaan AI

Paket ini dibuat dengan bantuan AI untuk kode Python, eksperimen, perhitungan, visualisasi, dan penulisan dokumen, mengikuti pembaruan izin dosen yang disampaikan oleh mahasiswa. Mahasiswa tetap perlu memeriksa, memahami, dan mampu menjelaskan kode, parameter, output, dan interpretasi sebelum pengumpulan.


## Publikasi Colab dan GitHub

Notebook dan semua file repository tersedia lokal dalam ZIP ini. URL Colab belum dapat dibagikan sebelum notebook diunggah ke akun Google pemilik. GitHub remote belum dibuat sebelum akun GitHub dihubungkan; ikuti `GITHUB_PUBLISH.md`. Setelah repo publik tersedia, notebook dapat dibuka melalui Colab dari GitHub.
