# Model Card - Benchmark Final

## Model terpilih
MLP/ANN dengan input 4 kuartal historis dan 12 variabel per kuartal, flatten 48 features, dense hidden 16 ReLU, dense hidden 8 ReLU, output 1, MSE loss, Adam, learning rate 0.01, batch size 16, 113 epoch.

## Tujuan
Benchmark prediksi level US real GDP satu kuartal ke depan pada data historis. Bukan alat kebijakan ekonomi atau investasi.

## Data
US Macroeconomic Data, 203 observations, 1959Q1–2009Q3, public domain, target realgdp. Input memakai nilai empat kuartal sebelumnya.

## Performa test
- MAE: 236.40
- RMSE: 256.95
- R²: 0.831
- Bias: -200.90
- Relative MAE: 1.88%
- Directional accuracy: 22.6%

## Batasan
Periode data usang (berakhir 2009Q3), sampel terbatas, satu negara, aggregate macro indicators, directional accuracy rendah, dan tidak ada validasi terhadap data sesudah 2009. Model tidak layak digunakan sebagai forecast ekonomi terkini tanpa data baru dan retraining.

## Files
`models/mlp.pt`, `models/scalers.joblib`, serta sumber training `src/complete_experiment.py`.
