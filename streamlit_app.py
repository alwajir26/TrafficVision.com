from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model_cnn_pelanggaran_lalu_lintas.keras"
IMAGE_SIZE = (224, 224)
CLASS_NAMES = [
    "Terobos lampu merah",
    "Tidak memakai helm",
    "Tidak memakai plat",
    "Tidak memakai spion",
]
CLASS_DETAILS = {
    "Terobos lampu merah": "Indikasi kendaraan menerobos sinyal lalu lintas.",
    "Tidak memakai helm": "Pengendara terindikasi tidak menggunakan helm.",
    "Tidak memakai plat": "Kendaraan terindikasi tidak menampilkan plat nomor.",
    "Tidak memakai spion": "Kendaraan terindikasi tidak dilengkapi spion.",
}

st.set_page_config(page_title="TrafficVision | Deteksi Pelanggaran", page_icon="🚦", layout="wide")

st.markdown("""
<style>
:root { --navy:#10243a; --blue:#176b87; --pale:#eef5fa; }
.stApp { background: #f4f7fb; }
.block-container { padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1280px; }
.hero { background: linear-gradient(120deg,#10243a 0%,#176b87 100%); padding: 28px 32px; border-radius: 18px; color: white; margin-bottom: 20px; }
.hero h1 { color: white; font-size: 2.25rem; margin: 0 0 6px 0; }
.hero p { color: #dcecf4; margin: 0; font-size: 1.02rem; }
.panel { background: white; border: 1px solid #e4eaf1; border-radius: 16px; padding: 20px; }
.small-muted { color:#64748b; font-size:.9rem; }
.result { background:#edf7f5; border:1px solid #c7e8df; padding:18px; border-radius:14px; }
div[data-testid="stMetric"] { background:white; padding:14px 16px; border:1px solid #e4eaf1; border-radius:14px; }
.stButton button[kind="primary"] { background: #176b87; border-color:#176b87; }
footer {visibility:hidden;}
</style>
<div class="hero">
  <h1>🚦 TrafficVision</h1>
  <p>Sistem Klasifikasi Pelanggaran Lalu Lintas Berbasis CNN — MobileNetV2</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Memuat model CNN...")
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"File model tidak ditemukan: {MODEL_PATH}")
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def prepare_image(uploaded_file):
    img = Image.open(uploaded_file)
    img = ImageOps.exif_transpose(img).convert("RGB")
    resized = img.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    # Sesuai model contoh: input RGB 224x224, rentang 0-255.
    # Layer Rescaling MobileNetV2 sudah berada di dalam model.
    array = np.asarray(resized, dtype=np.float32)
    return img, np.expand_dims(array, axis=0)

with st.sidebar:
    st.markdown("## ⚙️ Informasi Sistem")
    st.write("**Arsitektur:** MobileNetV2")
    st.write("**Metode:** Transfer Learning CNN")
    st.write("**Input:** RGB 224 × 224")
    st.write("**Keluaran:** 4 kelas")
    st.divider()
    st.markdown("### Kategori yang dikenali")
    for i, name in enumerate(CLASS_NAMES, start=1):
        st.write(f"{i}. {name}")
    st.warning("Hasil adalah prediksi model, bukan bukti resmi pelanggaran. Verifikasi secara manual tetap diperlukan.")

st.markdown("### Analisis gambar kendaraan")
st.markdown('<p class="small-muted">Unggah satu gambar kendaraan. Sistem akan memproses gambar dan menampilkan kelas dengan skor prediksi tertinggi.</p>', unsafe_allow_html=True)

upload_col, result_col = st.columns([1, 1], gap="large")
with upload_col:
    st.markdown("#### 1. Masukkan gambar")
    uploaded = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png", "webp", "bmp"], help="Format JPG, JPEG, PNG, WEBP, atau BMP.")
    if uploaded:
        try:
            uploaded.seek(0)
            preview, _ = prepare_image(uploaded)
            st.image(preview, caption="Gambar yang akan dianalisis", use_container_width=True)
            st.caption(f"Nama file: {uploaded.name} · Ukuran: {preview.width} × {preview.height} piksel")
        except Exception as e:
            st.error(f"Gambar tidak dapat dibaca: {e}")
            uploaded = None

with result_col:
    st.markdown("#### 2. Hasil klasifikasi")
    if not uploaded:
        st.info("Unggah gambar terlebih dahulu untuk memulai deteksi.")
    else:
        if st.button("🔍 Mulai Deteksi", type="primary", use_container_width=True):
            try:
                uploaded.seek(0)
                _, tensor = prepare_image(uploaded)
                model = load_model()
                raw = np.asarray(model.predict(tensor, verbose=0)[0], dtype=np.float64).reshape(-1)
                if raw.size != len(CLASS_NAMES):
                    st.error(f"Jumlah output model ({raw.size}) tidak sesuai dengan jumlah kelas aplikasi ({len(CLASS_NAMES)}). Periksa model dan pemetaan kelas.")
                else:
                    idx = int(np.argmax(raw))
                    score = float(raw[idx])
                    st.session_state["last_prediction"] = {
                        "class": CLASS_NAMES[idx],
                        "score": score,
                        "scores": raw.tolist(),
                    }
            except Exception as e:
                st.error(f"Proses deteksi gagal: {e}")
                st.exception(e)

    result = st.session_state.get("last_prediction")
    if result:
        st.markdown('<div class="result">', unsafe_allow_html=True)
        st.success("Analisis gambar selesai")
        st.markdown(f"### {result['class']}")
        st.write(CLASS_DETAILS[result['class']])
        st.metric("Skor prediksi tertinggi", f"{result['score'] * 100:.2f}%")
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown("**Rincian skor setiap kelas**")
        for label, value in zip(CLASS_NAMES, result["scores"]):
            st.write(f"{label} — {value * 100:.2f}%")
            st.progress(float(np.clip(value, 0, 1)))
        st.caption("Skor prediksi menunjukkan keluaran model untuk gambar ini dan tidak sama dengan akurasi pengujian model.")

st.divider()
left, mid, right = st.columns(3)
left.metric("Arsitektur", "MobileNetV2")
mid.metric("Ukuran input", "224 × 224")
right.metric("Jumlah kelas", "4")
st.caption("TrafficVision · Aplikasi demonstrasi klasifikasi gambar pelanggaran lalu lintas")
