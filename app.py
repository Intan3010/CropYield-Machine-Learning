import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="CropYield",
    page_icon="🌱",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("crop_yield_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("yield_df.csv")

model = load_model()
df = load_data()

st.title("CropYield")
st.subheader("Sistem Prediksi Hasil Panen")

st.write(
    "Aplikasi Machine Learning untuk memprediksi "
    "hasil panen berdasarkan faktor lingkungan "
    "dan penggunaan pestisida."
)

st.divider()

st.header("Masukkan Data Pertanian")

col1, col2 = st.columns(2)

with col1:
    area = st.selectbox(
        "Pilih Negara",
        sorted(df["Area"].dropna().unique())
    )

    item = st.selectbox(
        "Pilih Jenis Tanaman",
        sorted(df["Item"].dropna().unique())
    )

    year = st.number_input(
        "Tahun",
        min_value=1990,
        max_value=2030,
        value=2013,
        step=1
    )

with col2:
    rainfall = st.number_input(
        "Curah Hujan (mm/tahun)",
        min_value=0.0,
        value=1000.0
    )

    pesticides = st.number_input(
        "Penggunaan Pestisida (ton)",
        min_value=0.0,
        value=100.0
    )

    temperature = st.number_input(
        "Suhu Rata-rata (°C)",
        min_value=-10.0,
        max_value=50.0,
        value=20.0
    )

st.divider()

if st.button("Prediksi Hasil Panen", use_container_width=True):
    input_data = pd.DataFrame([{
        "Area": area,
        "Item": item,
        "Year": year,
        "average_rain_fall_mm_per_year": rainfall,
        "pesticides_tonnes": pesticides,
        "avg_temp": temperature
    }])

    try:
        prediction = model.predict(input_data)[0]
        prediction_ton = prediction / 10000

        st.success("Prediksi berhasil dilakukan!")
        st.metric(
            "Estimasi Hasil Panen",
            f"{prediction_ton:,.2f} ton/ha"
        )
        st.write("Data yang dimasukkan:")
        st.dataframe(input_data, use_container_width=True)

    except Exception as error:
        st.error(f"Prediksi gagal: {error}")

st.divider()
st.caption("CropYield | Random Forest Regression | Machine Learning Project")
