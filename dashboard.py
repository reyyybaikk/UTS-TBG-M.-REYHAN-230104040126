import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression
import pickle
import os

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(
    page_title="UTS Big Data - Smart Retail Visitor Prediction",
    page_icon="🛒",
    layout="wide"
)

# ==============================
# ABSOLUTE PATH
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VISITOR_TOTAL_PATH = os.path.join(BASE_DIR, "output", "visitor_total")
VISITOR_TIME_PATH = os.path.join(BASE_DIR, "output", "visitor_time")
ML_VISITOR_PATH = os.path.join(BASE_DIR, "output", "ml_visitor")
MODEL_PATH = os.path.join(BASE_DIR, "models", "linear_regression_visitor.pkl")

# ==============================
# LOAD DATA
# ==============================
@st.cache_data
def load_data():
    visitor_total = pd.read_parquet(VISITOR_TOTAL_PATH)
    visitor_time = pd.read_parquet(VISITOR_TIME_PATH)
    ml_visitor = pd.read_parquet(ML_VISITOR_PATH)

    visitor_time["time_window"] = pd.to_datetime(visitor_time["time_window"])

    return visitor_total, visitor_time, ml_visitor

visitor_total, visitor_time, ml_visitor = load_data()

# ==============================
# LOAD OR TRAIN MODEL
# ==============================
def load_or_train_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as file:
            model = pickle.load(file)
    else:
        X = ml_visitor[["hour"]]
        y = ml_visitor["visitor_count"]

        model = LinearRegression()
        model.fit(X, y)

    return model

model = load_or_train_model()

# ==============================
# SIDEBAR
# ==============================
st.sidebar.title("⚙️ Filter Dashboard")

zones = sorted(visitor_time["zone"].unique().tolist())
selected_zone = st.sidebar.selectbox(
    "Pilih Zona",
    ["Semua Zona"] + zones
)

prediction_hour = st.sidebar.slider(
    "Pilih Jam untuk Prediksi",
    min_value=0,
    max_value=23,
    value=12
)

# ==============================
# FILTER DATA
# ==============================
if selected_zone == "Semua Zona":
    filtered_time = visitor_time.copy()
    filtered_total = visitor_total.copy()
else:
    filtered_time = visitor_time[visitor_time["zone"] == selected_zone]
    filtered_total = visitor_total[visitor_total["zone"] == selected_zone]

# ==============================
# HEADER
# ==============================
st.title("🛒 Smart Retail Visitor Prediction System")
st.write("Dashboard UTS Teknologi Big Data - M. Reyhan / 230104040126")

st.markdown("---")

# ==============================
# KPI
# ==============================
total_pengunjung = int(filtered_total["total_visitor"].sum())
jumlah_zona = filtered_total["zone"].nunique()

if not filtered_time.empty:
    jam_tersibuk_row = filtered_time.groupby("time_window")["visitor_count"].sum().reset_index()
    jam_tersibuk_row = jam_tersibuk_row.sort_values("visitor_count", ascending=False).iloc[0]
    jam_tersibuk = jam_tersibuk_row["time_window"]
    jumlah_jam_tersibuk = int(jam_tersibuk_row["visitor_count"])
else:
    jam_tersibuk = "-"
    jumlah_jam_tersibuk = 0

prediction_df = pd.DataFrame({"hour": [prediction_hour]})
predicted_visitor = model.predict(prediction_df)[0]
predicted_visitor = max(0, int(predicted_visitor))

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Pengunjung", f"{total_pengunjung:,}")

with col2:
    st.metric("Jumlah Zona", jumlah_zona)

with col3:
    if jam_tersibuk != "-":
        st.metric("Jam Tersibuk", jam_tersibuk.strftime("%H:%M"))
    else:
        st.metric("Jam Tersibuk", "-")

with col4:
    st.metric(
        f"Prediksi Jam {prediction_hour}:00",
        f"{predicted_visitor:,} orang"
    )

st.markdown("---")

# ==============================
# GRAFIK TREN PENGUNJUNG
# ==============================
st.subheader("📈 Grafik Tren Pengunjung Tiap 15 Menit")

if selected_zone == "Semua Zona":
    fig_trend = px.line(
        filtered_time,
        x="time_window",
        y="visitor_count",
        color="zone",
        markers=True,
        title="Tren Pengunjung Berdasarkan Zona"
    )
else:
    fig_trend = px.line(
        filtered_time,
        x="time_window",
        y="visitor_count",
        markers=True,
        title=f"Tren Pengunjung Zona {selected_zone}"
    )

fig_trend.update_layout(
    xaxis_title="Waktu",
    yaxis_title="Jumlah Pengunjung",
    title_x=0.02
)

st.plotly_chart(fig_trend, use_container_width=True)

# ==============================
# GRAFIK TOTAL PENGUNJUNG PER ZONA
# ==============================
st.subheader("📊 Total Pengunjung Tiap Zona")

fig_total = px.bar(
    filtered_total,
    x="zone",
    y="total_visitor",
    text="total_visitor",
    title="Total Pengunjung Berdasarkan Zona"
)

fig_total.update_layout(
    xaxis_title="Zona",
    yaxis_title="Total Pengunjung",
    title_x=0.02
)

st.plotly_chart(fig_total, use_container_width=True)

# ==============================
# PREDIKSI MACHINE LEARNING
# ==============================
st.subheader("🤖 Prediksi Pengunjung Menggunakan Linear Regression")

hours = pd.DataFrame({"hour": list(range(0, 24))})
hours["predicted_visitor"] = model.predict(hours)
hours["predicted_visitor"] = hours["predicted_visitor"].apply(lambda x: max(0, int(x)))

fig_pred = px.line(
    hours,
    x="hour",
    y="predicted_visitor",
    markers=True,
    title="Prediksi Jumlah Pengunjung Berdasarkan Jam"
)

fig_pred.update_layout(
    xaxis_title="Jam",
    yaxis_title="Prediksi Jumlah Pengunjung",
    title_x=0.02
)

st.plotly_chart(fig_pred, use_container_width=True)

# ==============================
# DATASET AI
# ==============================
with st.expander("Lihat Dataset AI"):
    st.dataframe(ml_visitor, use_container_width=True)

# ==============================
# ANALISIS OTOMATIS
# ==============================
st.subheader("📝 Analisis Jam Sibuk Pengunjung")

zona_teramai = visitor_total.sort_values("total_visitor", ascending=False).iloc[0]

st.write(
    f"Berdasarkan hasil pengolahan data menggunakan PySpark, zona dengan total pengunjung tertinggi adalah "
    f"**{zona_teramai['zone']}** dengan jumlah **{int(zona_teramai['total_visitor']):,} pengunjung**."
)

st.write(
    f"Jam tersibuk berdasarkan tren pengunjung terjadi sekitar pukul "
    f"**{jam_tersibuk.strftime('%H:%M')}** dengan jumlah pengunjung sebanyak "
    f"**{jumlah_jam_tersibuk:,} pengunjung** pada interval waktu tersebut."
)

st.write(
    f"Model Machine Learning menggunakan **Linear Regression** memprediksi bahwa pada pukul "
    f"**{prediction_hour}:00**, jumlah pengunjung diperkirakan sebanyak "
    f"**{predicted_visitor:,} orang**."
)