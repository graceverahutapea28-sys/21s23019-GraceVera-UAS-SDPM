# Dokumentasi Teknis

## Arsitektur alur
Dataset Statsmodels → pembentukan quarter index → sequence window 4 → chronological split → scaler fit pada train (untuk eksperimen) → eksperimen parameter → pilih konfigurasi berdasarkan validation → refit pada train+validation → evaluasi satu kali pada test → artefak model dan pelaporan.

## Preprocessing
- Unit sample: satu kuartal target.
- Input: 4 kuartal historis × 12 fitur makroekonomi = 48 nilai per sampel.
- Target: real GDP untuk satu kuartal setelah window input.
- Jumlah sampel setelah windowing: 199.
- Split: 139 train, 29 validation, 31 test, sesuai urutan waktu.
- Train: target 1960Q1–1994Q3; validation: 1994Q4–2001Q4; test: 2002Q1–2009Q3.
- StandardScaler dipelajari hanya dari subset train selama eksperimen. Setelah konfigurasi dipilih, final model dilatih ulang pada train+validation dan scaler final dipelajari dari train+validation. Test tetap tidak disentuh sampai evaluasi akhir.

## Pencegahan leakage
Semua nilai fitur pada input sequence berasal dari empat kuartal sebelum waktu target. Tidak ada fitur kontemporer dari quarter target. Target `realgdp` pada quarter target tidak muncul di predictor. Tidak ada random shuffle saat split. Scaling tidak pernah fit menggunakan test.

## Model dan konfigurasi final
- Random Forest: 300 trees, max_depth=None, min_samples_leaf=1, max_features=1.0.
- MLP: input flatten 48; hidden 16 ReLU; hidden kedua 8 ReLU; dropout 0; output 1; MSE loss; Adam lr=0.01; batch 16; 113 epoch pada refit final.
- LSTM: window 4, 12 input features, hidden 16, linear output 1; Adam lr=0.003; batch 16; 197 epoch.
- GRU: window 4, 12 input features, hidden 16, linear output 1; Adam lr=0.003; batch 16; 130 epoch.

Target dan input distandardisasi untuk neural networks. Metrik dikembalikan ke satuan real GDP aslinya sebelum dihitung.

## Metrik
MAE, RMSE, R², bias (mean prediction minus actual), relative MAE terhadap mean test target, serta directional accuracy perubahan quarter-on-quarter. R² negatif menunjukkan model lebih buruk daripada baseline prediksi rata-rata test untuk variasi target pada periode tersebut.

## Reproduksi dan file
Jalankan `src/complete_experiment.py`. Model dan scaler berada di `models/`; data `data/macrodata.csv`; eksperimen `experiments/`; metrik di `outputs/metrics/`; grafik di `outputs/figures/`.
