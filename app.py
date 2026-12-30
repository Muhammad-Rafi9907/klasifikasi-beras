from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Klasifikasi Beras", page_icon="🌾")


@st.cache_resource
def muat_model():
    return joblib.load(Path(__file__).parent / "model_beras.pkl")


try:
    paket = muat_model()
except FileNotFoundError:
    st.error("File model_beras.pkl tidak ditemukan. Letakkan di folder yang sama dengan app.py.")
    st.stop()

LABEL = {
    "Area": "Luas butir (piksel)",
    "Perimeter": "Keliling (piksel)",
    "Major_Axis_Length": "Panjang sumbu utama",
    "Minor_Axis_Length": "Panjang sumbu pendek",
    "Eccentricity": "Eccentricity (kelonjongan)",
    "Convex_Area": "Luas cembung (piksel)",
    "Extent": "Extent (rasio terhadap kotak pembatas)",
}

st.title("🌾 Klasifikasi Beras Cammeo dan Osmancik")
st.write(f"Model: **{paket['nama']}**. Akurasi pada data uji: "
         f"**{paket['metrik']['Akurasi']:.2%}**")

pilihan = {f"Contoh {c['Class']}": c for c in paket["contoh"]}
nama_contoh = st.selectbox("Isi form dengan contoh data", list(pilihan))
contoh = pilihan[nama_contoh]

kolom = st.columns(2)
input_data = {}
for i, f in enumerate(paket["fitur"]):
    input_data[f] = kolom[i % 2].number_input(
        LABEL[f],
        min_value=0.0,
        value=float(contoh[f]),
        format="%.4f",
        key=f"{nama_contoh}_{f}",
    )

if st.button("Klasifikasikan", type="primary"):
    if (any(v <= 0 for v in input_data.values())
            or input_data["Eccentricity"] >= 1 or input_data["Extent"] > 1):
        st.error("Input tidak valid. Semua nilai harus lebih dari 0, Eccentricity "
                 "harus di bawah 1, dan Extent maksimal 1.")
        st.stop()

    di_luar = [LABEL[f] for f, v in input_data.items()
               if not paket["min"][f] <= v <= paket["max"][f]]
    if di_luar:
        st.warning("Di luar rentang data latih, hasil kurang dapat dipercaya: "
                   + ", ".join(di_luar))
    X = pd.DataFrame([input_data], columns=paket["fitur"])
    st.success(f"Jenis beras: **{paket['model'].predict(X)[0]}**")
