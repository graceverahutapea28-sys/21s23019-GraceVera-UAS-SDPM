# Log dan interpretasi 10 eksperimen

Seluruh eksperimen berikut tercatat pada `experiments/experiment_log.csv`; validation set digunakan untuk memilih konfigurasi. Tidak ada pemilihan konfigurasi dengan test set.

1. E1 - Hitung neuron manual vs PyTorch: weighted sum manual dan framework sama-sama 0.020000, beda 0.00000000.
2. E2 - Hidden width MLP: 8 neuron MAE validation 237.17; 16 neuron 270.60; 32 neuron 329.09. Pada uji ini 8 neuron menghasilkan error terendah.
3. E3 - Aktivasi: ReLU 270.60 vs tanh 1,154.39. ReLU lebih baik pada konfigurasi ini.
4. E4 - Optimizer: Adam 270.60 vs RMSprop 148.57. RMSprop lebih baik pada eksperimen terkontrol ini, walau konfigurasi akhir global terpilih oleh kombinasi learning rate pada E5.
5. E5 - Learning rate Adam: 0.001 menghasilkan 351.67; 0.003 menghasilkan 270.60; 0.01 menghasilkan 108.98. Nilai 0.01 terpilih di antara ketiga percobaan ini.
6. E6 - Batch size: 16 menghasilkan 270.60; 32 menghasilkan 329.17; 64 menghasilkan 310.72. Batch 16 lebih baik.
7. E7 - Dropout: 0 menghasilkan 270.60; 0.2 menghasilkan 306.42. Dropout tidak membantu pada data kecil ini.
8. E8 - Recurrent: LSTM 1,080.15 vs GRU 827.38. GRU lebih baik pada window 4 kuartal.
9. E9 - GRU window: 2 kuartal 851.02; 4 kuartal 827.38; 8 kuartal 840.71. Window 4 terendah.
10. E10 - Random Forest depth: max_depth=4 MAE 1,674.98; None MAE 1,599.65. Kedalaman tak dibatasi lebih baik pada uji ini.

Nilai MAE eksperimen di atas dihitung pada validation set dan dinyatakan dalam miliar US$ chained 2005 (SAAR). Hasil buruk tetap dipertahankan untuk menunjukkan sensitivitas terhadap desain model.
