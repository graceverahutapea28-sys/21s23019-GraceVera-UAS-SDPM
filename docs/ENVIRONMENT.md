# Environment dan Reproduksibilitas

| Komponen | Versi aktual eksekusi |
|---|---|
| Python | 3.13.5 |
| NumPy | 2.3.5 |
| Pandas | 2.2.3 |
| Scikit-learn | 1.8.0 |
| PyTorch | 2.10.0+cpu |
| Statsmodels | 0.14.6 |
| Random seed | 42 |
| Runtime | CPU; 1 thread pada pipeline ini |

## Menjalankan
1. `python -m venv .venv` dan aktifkan environment.
2. `pip install -r requirements.txt`.
3. Dari root folder, jalankan `python src/complete_experiment.py`.
4. Jalankan notebook secara berurutan untuk ringkasan dan visualisasi.

Pipeline mengekspor model, scaler, hasil eksperimen, tabel metrik, prediksi test, metadata, dan grafik. Perbedaan versi library atau perangkat keras dapat menyebabkan perbedaan kecil pada durasi dan nilai numerik.
