import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

JUDUL = "Sistem Rekomendasi Sepeda Motor Berdasarkan Spesifikasi Mesin"
DESKRIPSI = (
    "Isi spesifikasi mesin, lalu model Random Forest menebak jenis motornya "
    "dan menampilkan motor nyata yang spesifikasinya paling mirip."
)

st.set_page_config(page_title=JUDUL, layout="centered")


@st.cache_resource
def muat():
    model = joblib.load("model.pkl")
    with open("info_fitur.json", encoding="utf-8") as f:
        info = json.load(f)
    ref = pd.read_csv("referensi_motor.csv")
    return model, info, ref


model, info, ref = muat()
kol_angka = list(info["kolom_angka"].keys())

st.title(JUDUL)
st.write(DESKRIPSI)
st.divider()

st.subheader("Spesifikasi mesin")
kolom_ui = st.columns(3)
nilai = {}
for i, nama in enumerate(info["urutan_kolom"]):
    wadah = kolom_ui[i % 3]
    if nama in info["kolom_angka"]:
        a = info["kolom_angka"][nama]
        nilai[nama] = wadah.number_input(
            nama, min_value=a["min"], max_value=a["max"], value=a["median"]
        )
    else:
        nilai[nama] = wadah.selectbox(nama, info["kolom_kategori"][nama])

st.divider()

if st.button("Rekomendasikan", type="primary"):
    data = pd.DataFrame([nilai])[info["urutan_kolom"]]
    hasil = int(model.predict(data)[0])
    jenis = info["kelas"][hasil]

    st.subheader("Jenis motor yang cocok")
    st.metric("Prediksi model", jenis)

    proba = model.predict_proba(data)[0]
    top3 = sorted(zip(info["kelas"], proba), key=lambda x: -x[1])[:3]
    for nama_kelas, p in top3:
        st.write(f"{nama_kelas}: {p:.0%}")
    st.caption("Skor adalah keluaran model, bukan probabilitas pasti.")

    st.subheader("Motor serupa")
    cocok = ref[ref[info["target"]] == jenis].dropna(subset=kol_angka).copy()
    if cocok.empty:
        st.write("Belum ada motor referensi untuk jenis ini.")
    else:
        rata = cocok[kol_angka].mean()
        sebar = cocok[kol_angka].std().replace(0, 1).fillna(1)
        masukan = pd.Series({k: nilai[k] for k in kol_angka})
        jarak = (((cocok[kol_angka] - masukan) / sebar) ** 2).sum(axis=1) ** 0.5
        cocok["Jarak"] = jarak.round(2)
        tampil = cocok.sort_values("Jarak").head(5)
        kolom_tampil = [k for k in ["Brand", "Model", "Year"] if k in tampil.columns]
        st.dataframe(
            tampil[kolom_tampil + kol_angka + ["Jarak"]],
            hide_index=True,
            use_container_width=True,
        )
        st.caption("Jarak lebih kecil berarti spesifikasi lebih mirip dengan masukanmu.")
