# Data Dictionary

Definisi berdasarkan dokumentasi Statsmodels: https://www.statsmodels.org/stable/datasets/generated/macrodata.html.

| Kolom | Definisi | Unit/catatan |
|---|---|---|
| year | Tahun pengamatan | 1959–2009 |
| quarter | Kuartal | 1–4 |
| realgdp | Produk domestik bruto riil | Miliar US$ chained 2005; seasonally adjusted annual rate; target dan lag prediktor |
| realcons | Konsumsi riil personal | Miliar US$ chained 2005; SAAR |
| realinv | Investasi domestik bruto swasta riil | Miliar US$ chained 2005; SAAR |
| realgovt | Konsumsi dan investasi bruto pemerintah federal riil | Miliar US$ chained 2005; SAAR |
| realdpi | Pendapatan disposable swasta riil | Miliar US$ chained 2005; SAAR |
| cpi | Consumer Price Index | 1982–84=100, seasonally adjusted |
| m1 | Uang beredar M1 nominal | Seasonally adjusted |
| tbilrate | Rata-rata tingkat Treasury bill 3 bulan | Persen |
| unemp | Tingkat pengangguran | Persen, seasonally adjusted |
| pop | Populasi | Juta orang |
| infl | Tingkat inflasi | Persen tahunan; definisi sesuai dataset |
| realint | Tingkat bunga riil | `tbilrate - infl` sesuai dataset |
| period | Penanda tahun-kuartal tambahan | Dibentuk untuk indexing |
| period_end | Timestamp akhir kuartal tambahan | Dibentuk untuk visualisasi |

## Pemeriksaan kualitas
- Baris sumber: 203.
- Variabel sumber: 14.
- Missing value pada 14 variabel sumber: 0.
- Baris duplikat: 0.
- Rentang: 1959Q1–2009Q3.
- Nilai minimum realgdp: 2,710.349.
- Nilai maksimum realgdp: 13,415.266.
- Rata-rata realgdp: 7,221.172.
- Deviasi standar realgdp: 3,214.956.

Kolom tambahan `gdp_growth_qoq_pct` dihitung untuk grafik dan memiliki satu nilai kosong pada observasi pertama karena tidak ada kuartal sebelumnya; kolom tersebut tidak digunakan sebagai fitur model.
