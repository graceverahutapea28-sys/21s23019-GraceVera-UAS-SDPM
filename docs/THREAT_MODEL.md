# Threat Model dan Responsible AI

## Aset
Dataset CSV, kode preprocessing, model weights, scaler, notebook, repository, dashboard, akun Colab/GitHub, serta kredensial bila kelak ada deployment.

| Ancaman | Skenario | Dampak | Kontrol defensif |
|---|---|---|---|
| Data poisoning | Data kuartal/indikator diubah tanpa otorisasi. | Model belajar dari pola ekonomi yang salah. | Provenance, checksum, validasi skema, review data, immutable raw source. |
| Adversarial input | Nilai input ekstrem atau tak konsisten dimasukkan. | Prediksi menyimpang. | Range checks, outlier alerts, input validation, fallback analyst. |
| Model theft | Checkpoint atau endpoint disalin pihak tak berwenang. | Kekayaan intelektual/model terpapar. | Akses minimum, private repository, kontrol file, audit log. |
| Model inversion | Query/output disalahgunakan untuk menyimpulkan informasi sensitif. | Potensi inferensi data latih jika memakai data sensitif. | Minimasi data, pembatasan query, review output. Dataset ini agregat dan public domain. |
| Prompt injection | Jika GenAI ditambahkan ke pipeline, prompt dari dokumen/data memanipulasi agent. | Aksi tool tidak sah atau interpretasi salah. | Pisahkan instruksi dan data, sandbox, allowlist tools, human approval. |
| API abuse | Endpoint forecast diserang dengan query berlebihan. | Gangguan layanan/biaya. | AuthN/AuthZ, rate limit, quota, monitoring, secret rotation. |
| Supply-chain vulnerabilities | Dependency atau model library rentan. | Eksekusi kode berbahaya atau kebocoran. | Pin versi, gunakan sumber tepercaya, scan dependency, patch, lockfile. |
| GenAI risks | Ringkasan otomatis mengarang angka atau sitasi. | Keputusan berdasarkan informasi salah. | Rujuk ke output terstruktur, validasi angka, sumber, human review. |

## Responsible AI
Model adalah benchmark historis untuk data agregat; tidak merepresentasikan kelompok individu. Keterbatasan periode harus ditampilkan jelas. Output tidak boleh dipakai otomatis untuk keputusan investasi, pemotongan tenaga kerja, atau pembiayaan. Setiap penggunaan nyata memerlukan data baru, monitoring drift, dokumentasi, pengawasan analis, dan prosedur koreksi.

Kerangka rujukan: NIST AI RMF 1.0 untuk pengelolaan risiko AI; NIST CSF 2.0 untuk mengorganisasi pengelolaan risiko cybersecurity.
