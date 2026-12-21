# Project Charter

## Identitas
- Mahasiswa: Grace Vera Hutapea
- NIM: 21S23019
- Mata kuliah: 21S4104 Sains Data dan Pembelajaran Mesin
- Jalur: B - Digital/Jasa (informasi dan business intelligence makroekonomi)
- Judul: Peramalan Produk Domestik Bruto Riil Amerika Serikat Menggunakan Machine Learning dan Deep Learning untuk Mendukung Perencanaan Bisnis

## Latar belakang dan masalah
Perencanaan bisnis dan jasa dapat dipengaruhi oleh perubahan kondisi ekonomi agregat. Informasi tentang tingkat aktivitas ekonomi dapat membantu analis menyusun skenario anggaran, kapasitas, persediaan, dan investasi. Proyek ini menguji apakah riwayat indikator makroekonomi kuartalan dapat digunakan untuk memperkirakan real GDP satu kuartal ke depan. Unit analisisnya adalah satu kuartal ekonomi AS, bukan perusahaan tertentu.

## Tujuan analitis
Membandingkan baseline Random Forest, MLP/ANN, LSTM, dan GRU dalam memprediksi real GDP pada kuartal selanjutnya menggunakan validasi kronologis dan metrik MAE, RMSE, R², bias, relative MAE, serta directional accuracy.

## Rumusan masalah
Bagaimana kemampuan model machine learning konvensional dan neural network dalam memperkirakan real GDP satu kuartal ke depan pada data historis, dan konfigurasi mana yang memberikan error level paling kecil pada periode yang tidak digunakan dalam training?

## Pertanyaan analitis
1. Bagaimana karakteristik data real GDP dan indikator makroekonomi pada periode 1959Q1–2009Q3?
2. Bagaimana perbandingan error Random Forest, MLP, LSTM, dan GRU pada test set kronologis?
3. Bagaimana perubahan ukuran hidden layer, aktivasi, optimizer, learning rate, batch size, dropout, arsitektur recurrent, panjang window, dan kedalaman pohon mengubah error validation?
4. Keputusan perencanaan bisnis apa yang dapat diinformasikan oleh indikator ekonomi agregat, dan data apa yang dibutuhkan untuk mengubahnya menjadi keputusan perusahaan?

## Data, input, target, output
- Sumber: Statsmodels macrodata (public domain).
- Periode: 1959Q1–2009Q3.
- Observasi: 203 kuartal; dataset sumber berisi 14 variabel.
- Input: window 4 kuartal dari 12 indikator, yaitu realgdp, realcons, realinv, realgovt, realdpi, cpi, m1, tbilrate, unemp, pop, infl, realint.
- Target: `realgdp` pada kuartal berikutnya.
- Output: estimasi level real GDP (miliar US$ chained 2005, seasonally adjusted annual rate).
- Pengguna konseptual: analis ekonomi/strategic planning dan perencana bisnis. Bukan stakeholder aktual yang diwawancarai.

## Batasan
Dataset berakhir 2009Q3; tidak boleh digunakan untuk menyatakan kondisi atau proyeksi ekonomi terkini. Data tidak memuat perusahaan, industri, biaya, kapasitas, penjualan, ataupun keputusan investasi. Rekomendasi hanya konseptual; keputusan firm-level membutuhkan indikator terbaru dan data perusahaan.
