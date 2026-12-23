# TrafficVision — Web Deteksi Pelanggaran Lalu Lintas

Aplikasi klasifikasi gambar berbasis CNN Transfer Learning MobileNetV2 menggunakan Streamlit.

## Kelas keluaran
1. Terobos lampu merah
2. Tidak memakai helm
3. Tidak memakai plat
4. Tidak memakai spion

## Struktur folder
```text
TrafficVision_Web_Deteksi/
├── streamlit_app.py
├── requirements.txt
├── README.md
└── models/
    └── model_cnn_pelanggaran_lalu_lintas.keras
```

## Menjalankan di Windows
Pastikan Python 3.10–3.12 terpasang. Buka CMD/Terminal di folder proyek, lalu jalankan:

```bash
py -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Browser akan membuka alamat lokal Streamlit (umumnya `http://localhost:8501`).

## Catatan preprocessing
Aplikasi mengikuti preprocessing dari proyek contoh: gambar diubah ke RGB, di-resize ke 224×224, dan diberikan sebagai float32 dalam rentang 0–255. Normalisasi MobileNetV2 diasumsikan sudah menjadi bagian dari model tersimpan. Jangan menambahkan normalisasi kedua tanpa memeriksa notebook training.

## Catatan penggunaan
- Skor prediksi bukan nilai akurasi model.
- Keluaran model bukan bukti resmi pelanggaran.
- Kelas "terobos lampu merah" tidak dapat dipastikan hanya dari satu foto diam; pembuktian kondisi lampu dan pergerakan kendaraan memerlukan konteks video/waktu.
- Model yang disertakan adalah model yang terdapat di ZIP contoh yang diberikan.
