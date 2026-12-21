# Draft LinkedIn

## Project: US Real GDP Forecasting with Machine Learning and Deep Learning

Saya menyelesaikan proyek analisis data untuk mempelajari peramalan Produk Domestik Bruto (GDP) riil Amerika Serikat satu kuartal ke depan menggunakan dataset makroekonomi publik dari Statsmodels (1959Q1–2009Q3).

Pipeline menggunakan split kronologis dan membandingkan Random Forest, MLP/ANN, LSTM, dan GRU. Sepuluh eksperimen menguji perhitungan neuron manual, kapasitas MLP, fungsi aktivasi, optimizer, learning rate, batch size, dropout, arsitektur recurrent, panjang window, dan kedalaman pohon.

**Hasil test terbaik:** MLP/ANN memperoleh MAE 236.40, RMSE 256.95, dan R² 0.831. Relative MAE sebesar 1.88% terhadap rata-rata target pada periode test. Directional accuracy hanya 22.6%, sehingga interpretasi model dibatasi pada error prediksi level dan bukan kemampuan membaca arah ekonomi.

**Batasan:** dataset berakhir pada 2009Q3 dan hanya mencakup indikator makroekonomi agregat. Hasil ini merupakan benchmark historis, bukan ramalan untuk kondisi ekonomi saat ini atau rekomendasi investasi.

Notebook: [tautan Colab setelah dipublikasikan]  
Repository: [tautan GitHub setelah diunggah]

#DataScience #MachineLearning #DeepLearning #TimeSeriesForecasting #BusinessIntelligence
