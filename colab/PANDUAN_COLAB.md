# Google Colab - membuka dan menjalankan notebook proyek

Notebook final: `notebooks/UAS_SDPM_Macrodata.ipynb`.

1. Buka https://colab.research.google.com/ lalu unggah `notebooks/UAS_SDPM_Macrodata.ipynb`.
2. Di panel Files Colab, unggah juga ZIP repository ke `/content`, lalu ekstrak:
   `!unzip -q /content/UAS_SDPM_Paket_Lengkap.zip -d /content`
3. Jalankan sel pertama. Notebook mencari folder `/content/UAS_SDPM_Paket_Lengkap` secara otomatis dan mengatur working directory.
4. Jalankan seluruh sel dari atas ke bawah. Untuk mereproduksi seluruh training dan 10 eksperimen, ubah `RUN_FULL_TRAINING = False` menjadi `True` pada bagian model dan eksperimen.
5. Bila dependensi belum tersedia, jalankan `!pip install -r /content/UAS_SDPM_Paket_Lengkap/requirements.txt`. Restart runtime bila diminta, lalu mulai dari sel pertama.
6. Setelah notebook berhasil dijalankan, tekan Share dan atur izin dosen sebagai Viewer atau siapa pun yang memiliki tautan dapat melihat sesuai arahan kelas.
7. Uji tautan dengan jendela privat/akun lain sebelum dikirim.

**URL publik belum dibuat otomatis** karena notebook harus disimpan dan dibagikan dari akun Google milik mahasiswa. Tempel tautan Colab final pada README atau laporan setelah pemilik membuat share link.
