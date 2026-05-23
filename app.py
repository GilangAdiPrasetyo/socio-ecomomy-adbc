
from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------------------
# Konfigurasi halaman
# --------------------------------------------------------------
st.set_page_config(
    page_title="Dashboard Sosio-Ekonomi Indonesia 2021",
    page_icon="🇮🇩",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = Path("2021socio_economic_indonesia.csv")

NUMERIC_COLS = [
    "Persentase_Penduduk_Miskin",
    "PDRB",
    "Angka_Harapan_Hidup",
    "Rata_rata_Lama_Sekolah",
    "Pengeluaran_per_Kapita",
]

DISPLAY_NAMES = {
    "Persentase_Penduduk_Miskin": "Persentase Penduduk Miskin (%)",
    "PDRB": "PDRB (miliar)",
    "log_PDRB": "Log PDRB",
    "Angka_Harapan_Hidup": "Angka Harapan Hidup (tahun)",
    "Rata_rata_Lama_Sekolah": "Rata-rata Lama Sekolah (tahun)",
    "Pengeluaran_per_Kapita": "Pengeluaran per Kapita",
}

# Warna dipakai lewat CSS dan Plotly template agar tampilan lebih rapi.
st.markdown(
    """
    <style>
    .main {background-color: #f7f9fc;}
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    .hero-card {
        background: linear-gradient(135deg, #0f766e 0%, #2563eb 100%);
        padding: 1.6rem 1.8rem;
        border-radius: 22px;
        color: white;
        margin-bottom: 1rem;
        box-shadow: 0 12px 30px rgba(15, 118, 110, 0.18);
    }
    .hero-card h1 {margin-bottom: .2rem; font-size: 2.1rem;}
    .hero-card p {font-size: 1rem; opacity: .95;}
    .metric-card {
        background: white;
        padding: 1.05rem 1.15rem;
        border-radius: 18px;
        border: 1px solid #e5e7eb;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
    }
    .metric-label {font-size: .82rem; color: #64748b; margin-bottom: .25rem;}
    .metric-value {font-size: 1.45rem; font-weight: 800; color: #0f172a;}
    .insight-box {
        background: #eef6ff;
        color: #0f172a;
        padding: 1rem 1.1rem;
        border-left: 5px solid #2563eb;
        border-radius: 14px;
        margin: .6rem 0 1rem 0;
    }
    .insight-box * {color: #0f172a;}
    .warning-box {
        background: #fff7ed;
        color: #7c2d12;
        padding: 1rem 1.1rem;
        border-left: 5px solid #f97316;
        border-radius: 14px;
        margin: .6rem 0 1rem 0;
    }
    .warning-box * {color: #7c2d12;}
    .help-box {
        background: #f8fafc;
        color: #0f172a;
        border: 1px solid #dbe4ee;
        border-radius: 14px;
        padding: 1rem 1.1rem;
        margin: .6rem 0 1.1rem 0;
    }
    .help-box * {color: #0f172a;}
    div[data-testid="stMetricValue"] {font-size: 1.6rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------
# Fungsi data
# --------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data_from_path(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return prepare_data(df)


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Menyeragamkan nama kolom dan tipe data."""
    rename_map = {
        "province": "Provinsi",
        "cities_reg": "Kota/Kabupaten",
        "poorpeople_percentage": "Persentase_Penduduk_Miskin",
        "reg_gdp": "PDRB",
        "life_exp": "Angka_Harapan_Hidup",
        "avg_schooltime": "Rata_rata_Lama_Sekolah",
        "exp_percap": "Pengeluaran_per_Kapita",
        "Persentase Penduduk Miskin": "Persentase_Penduduk_Miskin",
        "PDRB (dalam miliar)": "PDRB",
        "Angka Harapan Hidup (AHH)": "Angka_Harapan_Hidup",
        "Rata-rata Lama Sekolah": "Rata_rata_Lama_Sekolah",
        "Pengeluaran per Kapita": "Pengeluaran_per_Kapita",
    }
    df = df.rename(columns=rename_map).copy()

    required = ["Provinsi", "Kota/Kabupaten"] + NUMERIC_COLS
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Kolom berikut belum ditemukan: {missing}")

    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.drop_duplicates().dropna(subset=required).copy()
    df["log_PDRB"] = np.log1p(df["PDRB"])
    df["Label_Wilayah"] = df["Kota/Kabupaten"] + ", " + df["Provinsi"]
    return df


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def dataframe_to_excel_bytes(df: pd.DataFrame) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        df.to_excel(writer, index=False, sheet_name="data")
    return output.getvalue()


def make_metric_card(label: str, value: str):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def summarize_by_province(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("Provinsi", as_index=False)
        .agg(
            Jumlah_KabKota=("Kota/Kabupaten", "nunique"),
            Persentase_Penduduk_Miskin=("Persentase_Penduduk_Miskin", "mean"),
            PDRB=("PDRB", "mean"),
            Angka_Harapan_Hidup=("Angka_Harapan_Hidup", "mean"),
            Rata_rata_Lama_Sekolah=("Rata_rata_Lama_Sekolah", "mean"),
            Pengeluaran_per_Kapita=("Pengeluaran_per_Kapita", "mean"),
        )
        .sort_values("Persentase_Penduduk_Miskin", ascending=False)
    )


def cluster_feature_description(row: pd.Series, baseline: pd.Series, features: list[str]) -> str:
    """Membuat deskripsi singkat ciri cluster dibanding rata-rata data terfilter."""
    notes = []
    for feature in features:
        label = DISPLAY_NAMES.get(feature, feature)
        level = "tinggi" if row[feature] >= baseline[feature] else "rendah"
        notes.append(f"{label} {level}")
    return "; ".join(notes)


def run_regression(df: pd.DataFrame, y_col: str, x_cols: list[str]):
    model_df = df[[y_col] + x_cols].dropna().copy()
    if len(model_df) < len(x_cols) + 5:
        return None, None

    X = model_df[x_cols].copy()
    # Standardisasi agar besar koefisien antar variabel lebih mudah dibandingkan.
    X = (X - X.mean()) / X.std(ddof=0)
    X = sm.add_constant(X)
    y = model_df[y_col]
    model = sm.OLS(y, X).fit()

    result = pd.DataFrame(
        {
            "Variabel": model.params.index,
            "Koefisien_Terstandar": model.params.values,
            "p_value": model.pvalues.values,
        }
    )
    result["Signifikan_5persen"] = np.where(result["p_value"] < 0.05, "Ya", "Tidak")
    return model, result


def run_kmeans(df: pd.DataFrame, features: list[str], k: int):
    cluster_df = df.dropna(subset=features).copy()
    if len(cluster_df) <= k:
        raise ValueError("Jumlah data terlalu sedikit dibanding jumlah cluster.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cluster_df[features])

    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    cluster_df["Cluster"] = labels.astype(str)

    sil = silhouette_score(X_scaled, labels) if k > 1 and len(cluster_df) > k else np.nan

    pca = PCA(n_components=2, random_state=42)
    pca_result = pca.fit_transform(X_scaled)
    cluster_df["PC1"] = pca_result[:, 0]
    cluster_df["PC2"] = pca_result[:, 1]

    cluster_profile = cluster_df.groupby("Cluster")[features].mean().reset_index()
    cluster_count = cluster_df.groupby("Cluster").size().reset_index(name="Jumlah_KabKota")
    cluster_profile = cluster_count.merge(cluster_profile, on="Cluster", how="left")
    return cluster_df, cluster_profile, sil, pca.explained_variance_ratio_


def silhouette_table(df: pd.DataFrame, features: list[str], min_k: int = 2, max_k: int = 7) -> pd.DataFrame:
    temp = df.dropna(subset=features).copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(temp[features])
    rows = []
    for k in range(min_k, max_k + 1):
        if len(temp) <= k:
            continue
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        rows.append({"k": k, "Silhouette Score": silhouette_score(X_scaled, labels)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------
# Load data atau upload data
# --------------------------------------------------------------
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/9/9f/Flag_of_Indonesia.svg", width=90)
    st.title("Kontrol Dashboard")
    st.caption("Gunakan filter dan tombol untuk menjalankan analisis.")

    uploaded_file = st.file_uploader(
        "Opsional: upload CSV lain",
        type=["csv"],
        help="Kalau file CSV sudah ada di folder yang sama dengan app.py, bagian ini boleh dikosongkan.",
    )

try:
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        df = prepare_data(raw_df)
    else:
        if not DATA_PATH.exists():
            st.error("File 2021socio_economic_indonesia.csv belum ada. Upload CSV lewat sidebar atau letakkan file di folder yang sama dengan app.py.")
            st.stop()
        df = load_data_from_path(str(DATA_PATH))
except Exception as err:
    st.error(f"Data belum bisa dibaca: {err}")
    st.stop()


# --------------------------------------------------------------
# Sidebar filter
# --------------------------------------------------------------
with st.sidebar:
    st.divider()
    st.subheader("Filter Wilayah")
    all_provinces = sorted(df["Provinsi"].unique())
    selected_provinces = st.multiselect(
        "Provinsi",
        options=all_provinces,
        default=all_provinces,
    )

    search_city = st.text_input("Cari nama kota/kabupaten", placeholder="contoh: Sleman, Bandung, Jayapura")

    min_poverty, max_poverty = float(df["Persentase_Penduduk_Miskin"].min()), float(df["Persentase_Penduduk_Miskin"].max())
    poverty_range = st.slider(
        "Rentang kemiskinan (%)",
        min_value=round(min_poverty, 2),
        max_value=round(max_poverty, 2),
        value=(round(min_poverty, 2), round(max_poverty, 2)),
        step=0.10,
    )

    st.divider()
    st.subheader("Tampilan")
    top_n = st.slider("Jumlah baris top yang ditampilkan", 5, 30, 10)
    theme = st.selectbox("Tema grafik", ["plotly_white", "plotly", "simple_white"], index=0)

filtered = df[df["Provinsi"].isin(selected_provinces)].copy()
filtered = filtered[
    filtered["Persentase_Penduduk_Miskin"].between(poverty_range[0], poverty_range[1])
]
if search_city.strip():
    filtered = filtered[
        filtered["Kota/Kabupaten"].str.contains(search_city.strip(), case=False, na=False)
    ]

if filtered.empty:
    st.warning("Tidak ada data yang sesuai filter. Ubah pilihan provinsi, rentang kemiskinan, atau kata kunci pencarian.")
    st.stop()

prov_summary = summarize_by_province(filtered)


# --------------------------------------------------------------
# Header
# --------------------------------------------------------------
st.title("Dashboard Sosio-Ekonomi Indonesia 2021")
st.caption("Indonesia merupakan negara kepulauan di Asia Tenggara. Data tahun 2021 ini diambil dari laporan BPS, mencakup Provinsi, Kota/Kabupaten, Persentase Penduduk Miskin, PDRB (dalam miliar), Angka Harapan Hidup (AHH), Rata-rata Lama Sekolah, dan Pengeluaran per Kapita.")
st.markdown(
    """
    <div class="help-box">
    <b>Fungsi dashboard:</b> membantu membandingkan kondisi sosial-ekonomi 514 kabupaten/kota, mencari wilayah dengan kemiskinan/PDRB/pendidikan tertinggi, melihat hubungan antarindikator, lalu mengelompokkan kabupaten/kota yang mirip dengan K-Means.
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    make_metric_card("Kab/Kota", f"{filtered['Kota/Kabupaten'].nunique():,}")
with m2:
    make_metric_card("Provinsi", f"{filtered['Provinsi'].nunique():,}")
with m3:
    make_metric_card("Rata-rata Kemiskinan", f"{filtered['Persentase_Penduduk_Miskin'].mean():.2f}%")
with m4:
    make_metric_card("Rata-rata AHH", f"{filtered['Angka_Harapan_Hidup'].mean():.2f}")
with m5:
    make_metric_card("Rata-rata Sekolah", f"{filtered['Rata_rata_Lama_Sekolah'].mean():.2f}")

st.write("")

# Tombol insight cepat
btn1, btn2, btn3, btn4 = st.columns(4)
if "quick_view" not in st.session_state:
    st.session_state.quick_view = "none"

if btn1.button("🔎 Wilayah kemiskinan tertinggi", width="stretch"):
    st.session_state.quick_view = "poverty_high"
if btn2.button("🏙️ Kab/Kota PDRB tertinggi", width="stretch"):
    st.session_state.quick_view = "gdp_high"
if btn3.button("🎓 Pendidikan tertinggi", width="stretch"):
    st.session_state.quick_view = "school_high"
if btn4.button("🧹 Reset insight", width="stretch"):
    st.session_state.quick_view = "none"

if st.session_state.quick_view == "poverty_high":
    temp = filtered.nlargest(top_n, "Persentase_Penduduk_Miskin")[["Provinsi", "Kota/Kabupaten", "Persentase_Penduduk_Miskin", "PDRB", "Angka_Harapan_Hidup"]]
    st.markdown("<div class='insight-box'><b>Insight cepat:</b> tabel berikut menampilkan kabupaten/kota dengan persentase penduduk miskin tertinggi sesuai filter.</div>", unsafe_allow_html=True)
    st.dataframe(temp, width="stretch", hide_index=True)
elif st.session_state.quick_view == "gdp_high":
    temp = filtered.nlargest(top_n, "PDRB")[["Provinsi", "Kota/Kabupaten", "PDRB", "Persentase_Penduduk_Miskin", "Pengeluaran_per_Kapita"]]
    st.markdown("<div class='insight-box'><b>Insight cepat:</b> tabel berikut menampilkan kabupaten/kota dengan PDRB tertinggi sesuai filter.</div>", unsafe_allow_html=True)
    st.dataframe(temp, width="stretch", hide_index=True)
elif st.session_state.quick_view == "school_high":
    temp = filtered.nlargest(top_n, "Rata_rata_Lama_Sekolah")[["Provinsi", "Kota/Kabupaten", "Rata_rata_Lama_Sekolah", "Angka_Harapan_Hidup", "Pengeluaran_per_Kapita"]]
    st.markdown("<div class='insight-box'><b>Insight cepat:</b> tabel berikut menampilkan kabupaten/kota dengan rata-rata lama sekolah tertinggi.</div>", unsafe_allow_html=True)
    st.dataframe(temp, width="stretch", hide_index=True)

if st.session_state.quick_view != "none":
    st.markdown(
        "<div class='warning-box'>Klik <b>Reset insight</b> untuk kembali ke seluruh tab analisis.</div>",
        unsafe_allow_html=True,
    )
    st.stop()


# --------------------------------------------------------------
# Tabs utama
# --------------------------------------------------------------
tab_home, tab_questions, tab_eda, tab_relation, tab_cluster, tab_data = st.tabs(
    [
        "Ringkasan",
        "Pertanyaan Analisis",
        "EDA",
        "Hubungan & Regresi",
        "K-Means",
        "Data & Unduh",
    ]
)


# --------------------------------------------------------------
# Ringkasan
# --------------------------------------------------------------
with tab_home:
    st.subheader("Ringkasan Wilayah")
    summary_level = st.radio(
        "Level ringkasan",
        ["Kabupaten/Kota", "Provinsi"],
        horizontal=True,
        help="Pilih Kabupaten/Kota untuk melihat nama daerah satu per satu; pilih Provinsi untuk melihat rata-rata agregat provinsi.",
    )
    c1, c2 = st.columns([1.1, 1])

    if summary_level == "Kabupaten/Kota":
        city_rank = filtered.nlargest(top_n, "Persentase_Penduduk_Miskin").sort_values("Persentase_Penduduk_Miskin")
        with c1:
            fig = px.bar(
                city_rank,
                x="Persentase_Penduduk_Miskin",
                y="Label_Wilayah",
                orientation="h",
                text="Persentase_Penduduk_Miskin",
                title=f"Top {top_n} Kabupaten/Kota dengan Kemiskinan Tertinggi",
                template=theme,
            )
            fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig.update_layout(height=560, xaxis_title="Persentase penduduk miskin (%)", yaxis_title="")
            st.plotly_chart(fig, width="stretch")

        with c2:
            st.markdown("#### Daftar kabupaten/kota")
            city_table = filtered[
                [
                    "Provinsi",
                    "Kota/Kabupaten",
                    "Persentase_Penduduk_Miskin",
                    "PDRB",
                    "Angka_Harapan_Hidup",
                    "Rata_rata_Lama_Sekolah",
                    "Pengeluaran_per_Kapita",
                ]
            ].sort_values("Persentase_Penduduk_Miskin", ascending=False)
            st.dataframe(city_table.head(top_n).round(2), width="stretch", hide_index=True)
    else:
        with c1:
            fig = px.bar(
                prov_summary.head(top_n).sort_values("Persentase_Penduduk_Miskin"),
                x="Persentase_Penduduk_Miskin",
                y="Provinsi",
                orientation="h",
                text="Persentase_Penduduk_Miskin",
                title=f"Top {top_n} Provinsi dengan Rata-rata Kemiskinan Tertinggi",
                template=theme,
            )
            fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig.update_layout(height=520, xaxis_title="Persentase penduduk miskin (%)", yaxis_title="")
            st.plotly_chart(fig, width="stretch")

        with c2:
            st.markdown("#### Rata-rata indikator per provinsi")
            st.dataframe(
                prov_summary.round(2),
                width="stretch",
                hide_index=True,
            )

    st.markdown(
        """
        <div class="insight-box">
        <b>Cara baca:</b> gunakan level kabupaten/kota untuk melihat nama daerah satu per satu. Gunakan level provinsi untuk membaca pola agregat/rata-rata antarprovinsi.
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------
# Pertanyaan analisis
# --------------------------------------------------------------
with tab_questions:
    st.subheader("Pertanyaan Analisis yang Dipakai")
    st.markdown(
        """
        Dashboard ini diarahkan untuk menjawab empat pertanyaan analisis berikut:

        1. Bagaimana variasi persentase penduduk miskin antarprovinsi/kabupaten-kota di Indonesia tahun 2021?
        2. Bagaimana hubungan antara kondisi ekonomi daerah, khususnya PDRB dan pengeluaran per kapita, dengan persentase penduduk miskin?
        3. Bagaimana hubungan indikator pendidikan dan kesehatan, yaitu rata-rata lama sekolah dan angka harapan hidup, dengan kemiskinan?
        4. Apakah kabupaten/kota dapat dikelompokkan berdasarkan karakteristik sosial-ekonominya menggunakan K-Means clustering?
        """
    )

    q1, q2, q3, q4 = st.columns(4)
    if "question_choice" not in st.session_state:
        st.session_state.question_choice = "q1"

    if q1.button("Jawab P1", width="stretch"):
        st.session_state.question_choice = "q1"
    if q2.button("Jawab P2", width="stretch"):
        st.session_state.question_choice = "q2"
    if q3.button("Jawab P3", width="stretch"):
        st.session_state.question_choice = "q3"
    if q4.button("Jawab P4", width="stretch"):
        st.session_state.question_choice = "q4"

    choice = st.session_state.question_choice
    if choice == "q1":
        st.markdown("#### P1. Variasi kemiskinan antarwilayah")
        fig = px.box(
            filtered,
            x="Provinsi",
            y="Persentase_Penduduk_Miskin",
            points="outliers",
            title="Sebaran Persentase Penduduk Miskin per Provinsi",
            template=theme,
        )
        fig.update_layout(height=560, xaxis_tickangle=-45)
        st.plotly_chart(fig, width="stretch")
        st.markdown("<div class='insight-box'>Provinsi dengan boxplot lebih tinggi menunjukkan rata-rata/median kemiskinan kabupaten-kota yang cenderung lebih besar. Titik ekstrem tidak langsung dianggap salah karena dapat mencerminkan ketimpangan wilayah.</div>", unsafe_allow_html=True)

    elif choice == "q2":
        st.markdown("#### P2. Ekonomi daerah dan kemiskinan")
        fig = px.scatter(
            filtered,
            x="log_PDRB",
            y="Persentase_Penduduk_Miskin",
            color="Provinsi",
            hover_name="Kota/Kabupaten",
            trendline="ols",
            title="Hubungan Log PDRB dan Persentase Penduduk Miskin",
            template=theme,
        )
        st.plotly_chart(fig, width="stretch")
        st.markdown("<div class='insight-box'>Log PDRB digunakan supaya skala PDRB yang sangat lebar menjadi lebih stabil. Garis tren membantu melihat arah hubungan secara umum, tetapi tidak otomatis berarti hubungan sebab-akibat.</div>", unsafe_allow_html=True)

    elif choice == "q3":
        st.markdown("#### P3. Pendidikan, kesehatan, dan kemiskinan")
        metric = st.radio(
            "Pilih indikator sosial",
            ["Rata_rata_Lama_Sekolah", "Angka_Harapan_Hidup", "Pengeluaran_per_Kapita"],
            horizontal=True,
            format_func=lambda x: DISPLAY_NAMES.get(x, x),
        )
        fig = px.scatter(
            filtered,
            x=metric,
            y="Persentase_Penduduk_Miskin",
            color="Provinsi",
            hover_name="Kota/Kabupaten",
            trendline="ols",
            title=f"Hubungan {DISPLAY_NAMES.get(metric, metric)} dan Kemiskinan",
            template=theme,
        )
        st.plotly_chart(fig, width="stretch")
        st.markdown("<div class='insight-box'>Jika garis tren menurun, maka wilayah dengan indikator sosial lebih tinggi cenderung memiliki persentase kemiskinan lebih rendah pada data ini.</div>", unsafe_allow_html=True)

    else:
        st.markdown("#### P4. Segmentasi kabupaten/kota dengan K-Means")
        st.info("Buka tab K-Means, pilih jumlah cluster dan fitur, lalu tekan tombol **Jalankan K-Means**. Hasilnya akan muncul dalam bentuk plot PCA dan profil cluster.")


# --------------------------------------------------------------
# EDA
# --------------------------------------------------------------
with tab_eda:
    st.subheader("Exploratory Data Analysis")
    eda_c1, eda_c2 = st.columns([1, 1])

    with eda_c1:
        selected_var = st.selectbox(
            "Pilih variabel numerik",
            NUMERIC_COLS,
            format_func=lambda x: DISPLAY_NAMES.get(x, x),
            key="eda_var",
        )
        chart_type = st.radio(
            "Jenis grafik",
            ["Histogram", "Boxplot", "Violin"],
            horizontal=True,
        )
        show_by_province = st.checkbox("Warnai berdasarkan provinsi", value=False)

        if st.button("🎨 Buat grafik EDA", type="primary", width="stretch"):
            st.session_state.eda_ready = True

    with eda_c2:
        st.markdown("#### Statistik deskriptif")
        desc = filtered[NUMERIC_COLS].describe().T.round(3)
        st.dataframe(desc, width="stretch")

    if st.session_state.get("eda_ready", True):
        if chart_type == "Histogram":
            fig = px.histogram(
                filtered,
                x=selected_var,
                color="Provinsi" if show_by_province else None,
                marginal="box",
                nbins=30,
                title=f"Distribusi {DISPLAY_NAMES.get(selected_var, selected_var)}",
                template=theme,
            )
        elif chart_type == "Boxplot":
            fig = px.box(
                filtered,
                x="Provinsi" if show_by_province else None,
                y=selected_var,
                color="Provinsi" if show_by_province else None,
                points="outliers",
                title=f"Boxplot {DISPLAY_NAMES.get(selected_var, selected_var)}",
                template=theme,
            )
        else:
            fig = px.violin(
                filtered,
                x="Provinsi" if show_by_province else None,
                y=selected_var,
                color="Provinsi" if show_by_province else None,
                box=True,
                points="outliers",
                title=f"Violin Plot {DISPLAY_NAMES.get(selected_var, selected_var)}",
                template=theme,
            )
        fig.update_layout(height=520)
        if show_by_province:
            fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, width="stretch")

    st.markdown("#### Heatmap Korelasi")
    corr = filtered[NUMERIC_COLS].corr()
    heat = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Korelasi antar Variabel Numerik",
        template=theme,
    )
    heat.update_layout(height=520)
    st.plotly_chart(heat, width="stretch")


# --------------------------------------------------------------
# Hubungan dan regresi
# --------------------------------------------------------------
with tab_relation:
    st.subheader("Analisis Hubungan dan Regresi")

    left, right = st.columns([1, 1])
    with left:
        x_col = st.selectbox(
            "Variabel X",
            ["log_PDRB", "PDRB", "Angka_Harapan_Hidup", "Rata_rata_Lama_Sekolah", "Pengeluaran_per_Kapita"],
            format_func=lambda x: DISPLAY_NAMES.get(x, x),
            index=0,
        )
        y_col = st.selectbox(
            "Variabel Y",
            NUMERIC_COLS,
            format_func=lambda x: DISPLAY_NAMES.get(x, x),
            index=0,
        )
        color_col = st.selectbox("Pewarna", ["Provinsi", "Tidak ada"], index=0)

    with right:
        st.markdown("#### Pengaturan regresi")
        reg_y = st.selectbox(
            "Target regresi",
            NUMERIC_COLS,
            format_func=lambda x: DISPLAY_NAMES.get(x, x),
            index=0,
        )
        reg_x = st.multiselect(
            "Variabel penjelas",
            ["log_PDRB", "Angka_Harapan_Hidup", "Rata_rata_Lama_Sekolah", "Pengeluaran_per_Kapita"],
            default=["log_PDRB", "Angka_Harapan_Hidup", "Rata_rata_Lama_Sekolah", "Pengeluaran_per_Kapita"],
            format_func=lambda x: DISPLAY_NAMES.get(x, x),
        )

    if st.button("📈 Tampilkan scatter plot", type="primary", width="stretch"):
        st.session_state.scatter_ready = True

    if st.session_state.get("scatter_ready", True):
        fig = px.scatter(
            filtered,
            x=x_col,
            y=y_col,
            color=None if color_col == "Tidak ada" else color_col,
            hover_name="Kota/Kabupaten",
            hover_data=["Provinsi"],
            trendline="ols",
            title=f"Hubungan {DISPLAY_NAMES.get(x_col, x_col)} dan {DISPLAY_NAMES.get(y_col, y_col)}",
            template=theme,
        )
        fig.update_layout(height=560)
        st.plotly_chart(fig, width="stretch")

    run_reg = st.button("🧮 Jalankan regresi", type="primary", width="stretch")
    if run_reg:
        if not reg_x:
            st.warning("Pilih minimal satu variabel penjelas dulu.")
        else:
            model, reg_result = run_regression(filtered, reg_y, reg_x)
            if model is None:
                st.warning("Data terlalu sedikit untuk regresi setelah filter.")
            else:
                r1, r2, r3 = st.columns(3)
                r1.metric("R-squared", f"{model.rsquared:.3f}")
                r2.metric("Adj. R-squared", f"{model.rsquared_adj:.3f}")
                r3.metric("Jumlah observasi", f"{int(model.nobs):,}")

                st.dataframe(reg_result.round(4), width="stretch", hide_index=True)

                coef_only = reg_result[reg_result["Variabel"] != "const"].copy()
                if not coef_only.empty:
                    strongest = coef_only.reindex(coef_only["Koefisien_Terstandar"].abs().sort_values(ascending=False).index).iloc[0]
                    st.markdown(
                        f"<div class='insight-box'><b>Interpretasi cepat:</b> variabel dengan koefisien terstandar paling besar secara absolut adalah <b>{DISPLAY_NAMES.get(strongest['Variabel'], strongest['Variabel'])}</b>. Koefisien positif berarti bergerak searah dengan target, sedangkan koefisien negatif berarti berlawanan arah. Model ini bersifat asosiatif, bukan bukti kausal.</div>",
                        unsafe_allow_html=True,
                    )


# --------------------------------------------------------------
# K-Means
# --------------------------------------------------------------
with tab_cluster:
    st.subheader("K-Means Clustering Kabupaten/Kota")
    st.markdown(
        """
        <div class="help-box">
        <b>Pakai apa?</b> Bagian ini memakai <b>K-Means</b> untuk membagi kabupaten/kota ke beberapa kelompok berdasarkan kemiripan indikator. Data distandardisasi dulu agar satuan PDRB, umur harapan hidup, sekolah, dan pengeluaran tetap sebanding. <b>PCA</b> hanya dipakai untuk menggambar hasil cluster ke bidang 2D.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_left, c_right = st.columns([1, 1])
    with c_left:
        k = st.slider("Jumlah cluster (k)", min_value=2, max_value=7, value=3)
        cluster_features = st.multiselect(
            "Fitur untuk clustering",
            ["Persentase_Penduduk_Miskin", "log_PDRB", "Angka_Harapan_Hidup", "Rata_rata_Lama_Sekolah", "Pengeluaran_per_Kapita"],
            default=["Persentase_Penduduk_Miskin", "log_PDRB", "Angka_Harapan_Hidup", "Rata_rata_Lama_Sekolah", "Pengeluaran_per_Kapita"],
            format_func=lambda x: DISPLAY_NAMES.get(x, x),
        )
    with c_right:
        st.markdown("#### Tombol analisis")
        run_silhouette = st.button("🔍 Cek rekomendasi k", width="stretch")
        run_cluster = st.button("🚀 Jalankan K-Means", type="primary", width="stretch")

    if len(cluster_features) < 2:
        st.warning("Pilih minimal dua fitur untuk clustering.")
    else:
        if run_silhouette:
            sil_df = silhouette_table(filtered, cluster_features, 2, 7)
            if sil_df.empty:
                st.warning("Silhouette belum bisa dihitung karena data terlalu sedikit.")
            else:
                fig = px.line(sil_df, x="k", y="Silhouette Score", markers=True, title="Perbandingan Silhouette Score", template=theme)
                st.plotly_chart(fig, width="stretch")
                best_row = sil_df.sort_values("Silhouette Score", ascending=False).iloc[0]
                st.success(f"Berdasarkan silhouette score, kandidat k terbaik pada filter ini adalah k = {int(best_row['k'])}.")

        cluster_signature = (
            tuple(filtered["Label_Wilayah"].tolist()),
            tuple(cluster_features),
            int(k),
        )
        needs_cluster = (
            run_cluster
            or "cluster_result" not in st.session_state
            or st.session_state.get("cluster_signature") != cluster_signature
        )

        if needs_cluster or "cluster_result" in st.session_state:
            if needs_cluster:
                try:
                    cluster_df, cluster_profile, sil, var_ratio = run_kmeans(filtered, cluster_features, k)
                    st.session_state.cluster_result = (cluster_df, cluster_profile, sil, var_ratio, k, cluster_features)
                    st.session_state.cluster_signature = cluster_signature
                except Exception as err:
                    st.error(f"K-Means belum bisa dijalankan: {err}")
                    st.stop()

            cluster_df, cluster_profile, sil, var_ratio, saved_k, saved_features = st.session_state.cluster_result
            st.caption(f"Hasil terakhir: k = {saved_k}, fitur = {', '.join([DISPLAY_NAMES.get(x, x) for x in saved_features])}")

            m_a, m_b, m_c = st.columns(3)
            m_a.metric("Jumlah cluster", saved_k)
            m_b.metric("Silhouette score", f"{sil:.3f}" if pd.notna(sil) else "-")
            m_c.metric("Variansi PCA 2D", f"{(var_ratio.sum()*100):.1f}%")

            fig = px.scatter(
                cluster_df,
                x="PC1",
                y="PC2",
                color="Cluster",
                hover_name="Kota/Kabupaten",
                hover_data=["Provinsi", "Persentase_Penduduk_Miskin", "PDRB", "Angka_Harapan_Hidup", "Rata_rata_Lama_Sekolah", "Pengeluaran_per_Kapita"],
                title="Visualisasi Cluster dengan PCA",
                template=theme,
            )
            fig.update_layout(height=560)
            st.plotly_chart(fig, width="stretch")

            st.markdown("#### Profil rata-rata setiap cluster")
            baseline = filtered[saved_features].mean()
            profile_view = cluster_profile.copy()
            profile_view["Ciri utama dibanding rata-rata filter"] = profile_view.apply(
                lambda row: cluster_feature_description(row, baseline, saved_features),
                axis=1,
            )
            st.dataframe(profile_view.round(2), width="stretch", hide_index=True)

            st.markdown("#### Kabupaten/kota dalam cluster")
            cluster_options = ["Semua"] + sorted(cluster_df["Cluster"].unique(), key=lambda x: int(x))
            selected_cluster = st.selectbox("Pilih cluster yang ingin dilihat", cluster_options)
            member_df = cluster_df.copy()
            if selected_cluster != "Semua":
                member_df = member_df[member_df["Cluster"] == selected_cluster]
            member_cols = ["Cluster", "Provinsi", "Kota/Kabupaten"] + saved_features
            st.dataframe(
                member_df[member_cols].sort_values(["Cluster", "Provinsi", "Kota/Kabupaten"]).round(2),
                width="stretch",
                hide_index=True,
            )

            st.download_button(
                "⬇️ Download hasil cluster CSV",
                data=dataframe_to_csv_bytes(cluster_df),
                file_name="hasil_cluster_sosio_ekonomi_2021.csv",
                mime="text/csv",
                width="stretch",
            )
        else:
            st.markdown("<div class='warning-box'>Klik tombol <b>Jalankan K-Means</b> untuk membuat segmentasi kabupaten/kota.</div>", unsafe_allow_html=True)


# --------------------------------------------------------------
# Data dan unduh
# --------------------------------------------------------------
with tab_data:
    st.subheader("Data yang Dipakai Dashboard")
    st.write(f"Data setelah filter: **{len(filtered):,}** baris.")

    selected_cols = st.multiselect(
        "Pilih kolom yang ingin ditampilkan",
        options=list(filtered.columns),
        default=["Provinsi", "Kota/Kabupaten"] + NUMERIC_COLS,
    )
    if selected_cols:
        st.dataframe(filtered[selected_cols].round(3), width="stretch", hide_index=True)
    else:
        st.info("Pilih minimal satu kolom.")

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "⬇️ Download data terfilter CSV",
            data=dataframe_to_csv_bytes(filtered),
            file_name="data_sosio_ekonomi_terfilter.csv",
            mime="text/csv",
            width="stretch",
        )
    with d2:
        st.download_button(
            "⬇️ Download ringkasan provinsi Excel",
            data=dataframe_to_excel_bytes(prov_summary.round(4)),
            file_name="ringkasan_provinsi_sosio_ekonomi_2021.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )

    st.markdown("#### Kualitas data")
    quality = pd.DataFrame(
        {
            "Kolom": df.columns,
            "Missing_Value": df.isna().sum().values,
            "Tipe_Data": [str(dtype) for dtype in df.dtypes.values],
        }
    )
    st.dataframe(quality, width="stretch", hide_index=True)
