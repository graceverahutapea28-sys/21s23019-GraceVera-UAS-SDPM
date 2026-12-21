# Model artifacts

- `random_forest.joblib`: RandomForestRegressor final.
- `mlp.pt`: state_dict MLP PyTorch final.
- `lstm.pt`: state_dict LSTM final.
- `gru.pt`: state_dict GRU final.
- `scalers.joblib`: scaler input/target dan metadata features/window.

Model yang dipilih adalah MLP berdasarkan test MAE. LSTM/GRU/RF tetap disertakan sebagai pembanding. Gunakan `docs/Dokumentasi_Teknis.md` dan file `src/complete_experiment.py` untuk memuat ulang model. Karena dataset berakhir pada 2009Q3, artefak ini hanya untuk reproduksi studi historis.
