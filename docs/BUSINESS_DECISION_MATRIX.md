# Keputusan Bisnis dan KPI

Keluaran adalah indikator ekonomi agregat, bukan data perusahaan. Tiga keputusan yang diusulkan merupakan aplikasi konseptual; implementasi memerlukan data internal terbaru.

| Keputusan | Pengguna konseptual | Keluaran yang mendukung | KPI pemantauan | Risiko/kebutuhan data |
|---|---|---|---|---|
| Menyusun dan memperbarui asumsi anggaran kuartalan | Finance/strategic planning | Proyeksi level aktivitas ekonomi dan interval/skenario | MAE, RMSE, relative MAE, forecast bias | Dataset berakhir 2009; perlu FRED terbaru, tingkat industri dan asumsi perusahaan. |
| Menentukan skenario kapasitas dan persediaan | Supply chain/operations planner | Skenario pertumbuhan atau perlambatan ekonomi | Error proyeksi dan directional accuracy | GDP agregat tidak setara dengan permintaan produk; perlu data penjualan, backlog, inventori, dan lead time. |
| Menilai waktu/risiko investasi dan ekspansi | Manajemen/strategic planning | Indikator aktivitas ekonomi dan skenario risiko | Bias forecast, error kuartal krisis, stabilitas lintas periode | Perlu biaya modal, arus kas, suku bunga terkini, sektor dan wilayah relevan. |

## KPI model yang diperoleh pada test
- MAE MLP: 236.40 miliar US$ chained 2005 (SAAR).
- RMSE MLP: 256.95 miliar US$ chained 2005 (SAAR).
- Relative MAE: 1.88% terhadap rata-rata target test.
- Bias MLP: -200.90 (prediksi rata-rata lebih rendah daripada aktual).
- Directional accuracy: 22.58% (7/31 kuartal); ini peringatan bahwa kemampuan memprediksi level tidak berarti baik memprediksi arah perubahan.

Tidak ada KPI finansial seperti penghematan biaya, ROI, atau tingkat layanan yang dihitung karena tidak ada data perusahaan.
