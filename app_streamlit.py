import pandas as pd
import joblib 
import streamlit as st

st.sidebar.title("Machine Learning")
st.sidebar.success("Dibuat oleh Irba Saifana")

st.set_page_config(
	page_title = "Regressi Penjualan Tomat",
	page_icon = ":tomato:"
)

st.title("Regresi Penjualan Tomat")
st.markdown("Aplikasi machine learning regression untuk menghitung total penjualan tomat berdasarkan `Harga`, `Hari`, `Cuaca`, dan `Promo`")

model_forest = joblib.load("model_forest.joblib")

harga = st.slider("Harga", 0, 2000, 7000)
hari = st.selectbox(
    "Hari",
    ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
)
cuaca = st.selectbox("Cuaca", ["Cerah", "Mendung", "Hujan"])
promo = st.pills("Promo", ["Ya", "Tidak"], default="Tidak")

if st.button("Prediksi"):
	data_baru = pd.DataFrame([[harga,hari,cuaca,promo]], columns=["Harga", "Hari", "Cuaca", "Promo"])
	prediksi = model_forest.predict(data_baru)[0]
	st.success(f"Model memprediksi total penjualan **{prediksi:.0f}**")
	st.balloons()



