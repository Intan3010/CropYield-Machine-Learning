import streamlit as st
import pandas as pd
import joblib


# ---------------------------------------------------------
# KONFIGURASI HALAMAN
# ---------------------------------------------------------
st.set_page_config(
    page_title="CropYield AI",
    page_icon="🌾",
    layout="wide"
)


# ---------------------------------------------------------
# TAMPILAN / CSS
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url(
        'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap'
    );

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: #f5f8f4;
    }

    [data-testid="stSidebar"] {
        background: #173f35;
    }

    [data-testid="stSidebar"] * {
        color: #f4fbf5 !important;
    }

    .hero {
        background: linear-gradient(
            115deg,
            #173f35,
            #24634b 60%,
            #4b9360
        );
        padding: 34px 38px;
        border-radius: 22px;
        color: white;
        margin: 4px 0 26px;
        box-shadow: 0 12px 30px #1b49351f;
    }

    .hero small {
        color: #ccebd2;
        letter-spacing: 2px;
        font-weight: 700;
    }

    .hero h1 {
        color: white;
        font-size: 36px;
        margin: 8px 0;
        font-weight: 800;
    }

    .hero p {
        color: #e0f0e3;
        margin: 0;
        font-size: 15px;
    }

    .heading {
        color: #183d32;
        font-size: 24px;
        font-weight: 800;
        margin: 8px 0 4px;
    }

    .sub {
        color: #718178;
        font-size: 13px;
        margin-bottom: 18px;
    }

    .metric-card {
        background: white;
        border: 1px solid #e5ece5;
        border-radius: 16px;
        padding: 20px;
        min-height: 112px;
        box-shadow: 0 4px 14px #1f412d0a;
    }

    .metric-label {
        color: #718178;
        font-size: 12px;
        font-weight: 700;
    }

    .metric-value {
        color: #173f35;
        font-size: 27px;
        font-weight: 800;
        margin-top: 7px;
    }

    .result {
        background: linear-gradient(120deg, #e3f5e8, #f4fbf4);
        border: 1px solid #c8e7d0;
        border-radius: 20px;
        padding: 25px 28px;
        margin: 18px 0;
    }

    .result-label {
        color: #477657;
        font-size: 13px;
        font-weight: 700;
    }

    .result-number {
        color: #174b35;
        font-size: 42px;
        font-weight: 800;
        line-height: 1.25;
        margin-top: 4px;
    }

    div.stButton > button,
    div[data-testid="stFormSubmitButton"] button {
        background: linear-gradient(90deg, #246447, #398653);
        color: white;
        border: 0;
        border-radius: 11px;
        min-height: 48px;
        font-weight: 700;
    }

    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] button:hover {
        background: #1b5038;
        color: white;
        border: 0;
    }

    .stSelectbox label,
    .stNumberInput label {
        color: #345346 !important;
        font-weight: 600 !important;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #e5ece5;
        border-radius: 12px;
        overflow: hidden;
    }

    .footer {
        color: #8a9990;
        text-align: center;
        font-size: 11px;
        padding: 25px 0 8px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# MEMUAT MODEL DAN DATASET
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("crop_yield_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("yield_df.csv")


try:
    model = load_model()
    df = load_data()

except Exception as e:
    st.error(f"Gagal memuat model atau dataset: {e}")
    st.stop()


# ---------------------------------------------------------
# MEMERIKSA KOLOM DATASET
# ---------------------------------------------------------
required_columns = [
    "Area",
    "Item",
    "Year",
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    st.error(
        "Kolom dataset tidak ditemukan: "
        + ", ".join(missing_columns)
    )
    st.stop()


# ---------------------------------------------------------
# SIDEBAR / MENU NAVIGASI
# ---------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <h1 style="color:white;">🌾 CropYield AI</h1>
        <p style="color:#c5ddce;">
            Agriculture Prediction System
        </p>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    page = st.radio(
        "NAVIGASI",
        [
            "Dashboard",
            "Prediksi Panen",
            "Dataset"
        ]
    )

    st.markdown("---")
    st.markdown("**Tentang aplikasi**")

    st.write(
        "Sistem estimasi hasil panen menggunakan "
        "algoritma Random Forest Regression."
    )

    st.caption("Machine Learning Project • Versi 1.0")


# ---------------------------------------------------------
# HEADER UTAMA
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <small>SMART AGRICULTURE • MACHINE LEARNING</small>
        <h1>CropYield AI 🌱</h1>
        <p>
            Sistem prediksi hasil panen berdasarkan wilayah,
            jenis tanaman, curah hujan, penggunaan pestisida,
            dan suhu rata-rata.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# HALAMAN DASHBOARD
# ---------------------------------------------------------
if page == "Dashboard":

    st.markdown(
        """
        <div class="heading">Ringkasan Dashboard</div>
        <div class="sub">
            Gambaran umum dataset yang digunakan dalam sistem prediksi.
        </div>
        """,
        unsafe_allow_html=True
    )

    if df["Year"].notna().any():
        first_year = int(df["Year"].min())
        last_year = int(df["Year"].max())
    else:
        first_year = 0
        last_year = 0

    statistics = [
        ("TOTAL DATA", f"{len(df):,}", "📊"),
        ("NEGARA / WILAYAH", f"{df['Area'].nunique():,}", "🌍"),
        ("JENIS TANAMAN", f"{df['Item'].nunique():,}", "🌱"),
        ("RENTANG TAHUN", f"{first_year}–{last_year}", "📅")
    ]

    columns = st.columns(4)

    for column, (label, value, emoji) in zip(
        columns,
        statistics
    ):
        with column:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div style="font-size:20px;">{emoji}</div>
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")

    left_chart, right_chart = st.columns(2)

    with left_chart:
        st.markdown("### 🌾 Data per jenis tanaman")

        crop_counts = (
            df["Item"]
            .value_counts()
            .head(10)
            .sort_values()
        )

        st.bar_chart(crop_counts)

    with right_chart:
        st.markdown("### 🌍 Negara dengan data terbanyak")

        area_counts = (
            df["Area"]
            .value_counts()
            .head(10)
            .sort_values()
        )

        st.bar_chart(area_counts)

    st.info(
        "Buka menu **Prediksi Panen** pada sidebar "
        "untuk mencoba estimasi hasil panen."
    )


# ---------------------------------------------------------
# HALAMAN PREDIKSI PANEN
# ---------------------------------------------------------
elif page == "Prediksi Panen":

    st.markdown(
        """
        <div class="heading">Prediksi Hasil Panen</div>
        <div class="sub">
            Masukkan karakteristik pertanian untuk memperoleh
            estimasi hasil panen.
        </div>
        """,
        unsafe_allow_html=True
    )

    with st.form("prediction_form"):

        st.markdown("#### 📍 Informasi wilayah dan tanaman")

        left_column, right_column = st.columns(2)

        with left_column:
            area = st.selectbox(
                "Negara / Wilayah",
                sorted(df["Area"].dropna().unique())
            )

            item = st.selectbox(
                "Jenis Tanaman",
                sorted(df["Item"].dropna().unique())
            )

            year = st.number_input(
                "Tahun",
                min_value=1990,
                max_value=2030,
                value=2013,
                step=1
            )

        with right_column:
            rainfall = st.number_input(
                "Curah Hujan (mm/tahun)",
                min_value=0.0,
                value=1000.0,
                step=10.0
            )

            pesticides = st.number_input(
                "Penggunaan Pestisida (ton)",
                min_value=0.0,
                value=100.0,
                step=1.0
            )

            temperature = st.number_input(
                "Suhu Rata-rata (°C)",
                min_value=-10.0,
                max_value=50.0,
                value=20.0,
                step=0.5
            )

        st.markdown("---")

        submitted = st.form_submit_button(
            "🌱  Prediksi Hasil Panen",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame(
            [
                {
                    "Area": area,
                    "Item": item,
                    "Year": year,
                    "average_rain_fall_mm_per_year": rainfall,
                    "pesticides_tonnes": pesticides,
                    "avg_temp": temperature
                }
            ]
        )

        try:
            prediction = model.predict(input_data)[0]
            prediction_ton = prediction / 10000

            st.markdown(
                f"""
                <div class="result">
                    <div class="result-label">
                        HASIL ESTIMASI PANEN
                    </div>
                    <div class="result-number">
                        {prediction_ton:,.2f} ton/ha
                    </div>
                    <div style="color:#64806b;font-size:12px;">
                        Estimasi berdasarkan model Random Forest Regression.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("#### Ringkasan data prediksi")

            column_one, column_two, column_three = st.columns(3)

            column_one.metric("Negara / Wilayah", area)
            column_two.metric("Jenis Tanaman", item)
            column_three.metric("Tahun", str(int(year)))

            with st.expander("Lihat seluruh data input"):
                st.dataframe(
                    input_data,
                    use_container_width=True,
                    hide_index=True
                )

        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")

    else:
        st.info(
            "Lengkapi informasi pertanian, lalu tekan tombol "
            "**Prediksi Hasil Panen** untuk melihat estimasi."
        )


# ---------------------------------------------------------
# HALAMAN DATASET
# ---------------------------------------------------------
elif page == "Dataset":

    st.markdown(
        """
        <div class="heading">Dataset Pertanian</div>
        <div class="sub">
            Pratinjau data yang digunakan dalam aplikasi.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.dataframe(
        df.head(100),
        use_container_width=True,
        hide_index=True
    )

    dataset_information = pd.DataFrame(
        {
            "Nama Kolom": df.columns,
            "Jumlah Data Terisi": [
                int(df[column].notna().sum())
                for column in df.columns
            ],
            "Tipe Data": [
                str(df[column].dtype)
                for column in df.columns
            ]
        }
    )

    st.markdown("#### Informasi kolom")

    st.dataframe(
        dataset_information,
        use_container_width=True,
        hide_index=True
    )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.markdown(
    """
    <div class="footer">
        CropYield AI • Random Forest Regression • Machine Learning Project
    </div>
    """,
    unsafe_allow_html=True
)
