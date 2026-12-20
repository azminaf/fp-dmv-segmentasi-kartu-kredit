"""
Dashboard Segmentasi Nasabah Kartu Kredit
Final Project Data Mining dan Visualisasi — ITS
Metode: K-Means & Agglomerative Hierarchical Clustering (Ward)
Data   : Credit Card Dataset for Clustering (Kaggle, arjunbhasin2013/ccdata)
"""
from pathlib import Path
import numpy as np
import sklearn
sklearn.set_config(working_memory=64)   # hindari MemoryError pada silhouette
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------
# Konfigurasi
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Segmentasi Nasabah Kartu Kredit",
    page_icon="💳",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [data-testid="stApp"], h1, h2, h3, h4, p, label, button, li, td, th {
    font-family: 'Poppins', sans-serif;
}
[data-testid="stApp"] { background: linear-gradient(135deg, #f3f8ff 0%, #e9f6f5 50%, #fdf1f3 100%); }
[data-testid="stApp"] h1, [data-testid="stApp"] h2, [data-testid="stApp"] h3 { color: #12263f; }

[data-testid="stSidebar"] { background: linear-gradient(180deg, #1d4e89 0%, #00798c 100%); }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] p,
[data-testid="stSidebar"] label, [data-testid="stSidebar"] span, [data-testid="stSidebar"] small { color: #ffffff; }

[data-testid="stMetric"] {
    background: #ffffff; border-radius: 16px; padding: 16px 20px;
    border-left: 6px solid #d1495b; box-shadow: 0 4px 14px rgba(29, 78, 137, 0.12);
}
[data-testid="stMetricValue"] { color: #1d4e89; font-weight: 700; }
[data-testid="stMetricLabel"] p { color: #334155; }

.stTabs [data-baseweb="tab-list"] { gap: 8px; flex-wrap: wrap; }
.stTabs [data-baseweb="tab"] { background: #ffffff; border-radius: 12px; padding: 8px 18px;
                               box-shadow: 0 2px 6px rgba(0,0,0,.06); }
.stTabs [data-baseweb="tab"] p { color: #111111; }
.stTabs [aria-selected="true"] { background: #1d4e89; }
.stTabs [aria-selected="true"] p { color: #ffffff; }
.stTabs [data-baseweb="tab-highlight"] { display: none; }

[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
    background: #ffffff; border-radius: 16px; overflow: hidden; box-shadow: 0 4px 14px rgba(0,0,0,.07);
}
[data-testid="stAlert"] { background: #e8f1fb; border-radius: 14px; }
[data-testid="stAlert"] p { color: #0f2a44; }
</style>
""", unsafe_allow_html=True)


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "CC GENERAL.csv"
if not DATA_PATH.exists() and (BASE_DIR / "CC_GENERAL.csv").exists():
    DATA_PATH = BASE_DIR / "CC_GENERAL.csv"
RANDOM_STATE = 42
VAR_THRESHOLD = 0.85          # PCA: ambil komponen sampai 85% variansi
K_RANGE = range(2, 9)
PALET = ["#1d4e89", "#d1495b", "#00798c", "#edae49", "#6a4c93", "#66a182", "#8d6346", "#3d3d3d"]

FITUR_PROFIL = [
    "BALANCE", "PURCHASES", "ONEOFF_PURCHASES", "INSTALLMENTS_PURCHASES",
    "CASH_ADVANCE", "PURCHASES_FREQUENCY", "CASH_ADVANCE_FREQUENCY",
    "CREDIT_LIMIT", "PAYMENTS", "PRC_FULL_PAYMENT",
]

DESKRIPSI_FITUR = {
    "BALANCE": "Saldo tagihan yang belum dibayar",
    "BALANCE_FREQUENCY": "Seberapa sering saldo diperbarui (0–1)",
    "PURCHASES": "Total nilai pembelian",
    "ONEOFF_PURCHASES": "Nilai pembelian sekali bayar (lunas langsung)",
    "INSTALLMENTS_PURCHASES": "Nilai pembelian dengan cicilan",
    "CASH_ADVANCE": "Nilai tarik tunai",
    "PURCHASES_FREQUENCY": "Frekuensi pembelian (0–1)",
    "ONEOFF_PURCHASES_FREQUENCY": "Frekuensi pembelian sekali bayar (0–1)",
    "PURCHASES_INSTALLMENTS_FREQUENCY": "Frekuensi pembelian cicilan (0–1)",
    "CASH_ADVANCE_FREQUENCY": "Frekuensi tarik tunai (0–1)",
    "CASH_ADVANCE_TRX": "Jumlah transaksi tarik tunai",
    "PURCHASES_TRX": "Jumlah transaksi pembelian",
    "CREDIT_LIMIT": "Limit kartu kredit",
    "PAYMENTS": "Total pembayaran oleh nasabah",
    "MINIMUM_PAYMENTS": "Total pembayaran minimum",
    "PRC_FULL_PAYMENT": "Proporsi tagihan yang dibayar penuh (0–1)",
    "TENURE": "Lama menjadi nasabah (bulan)",
}

STRATEGI = {
    "Pengguna Tarik Tunai": "Indikasi risiko kredit tertinggi (dataset tidak memuat label gagal bayar): "
        "saldo tinggi dibiayai tarik tunai dan jarang dilunasi penuh. "
        "Pantau ketat, tawarkan konversi saldo ke cicilan berbunga rendah, edukasi biaya tarik tunai.",
    "Pengguna Campuran": "Aktif belanja sekaligus tarik tunai. Arahkan ke transaksi belanja "
        "lewat cashback/poin dan batasi limit tarik tunai secara bertahap.",
    "Nasabah Pasif": "Jarang memakai kartu. Kampanye aktivasi: promo transaksi pertama, "
        "cashback merchant harian, pengingat lewat aplikasi.",
    "Pembelanja Cicilan": "Saldo rendah dan rajin mencicil. Tawarkan program cicilan 0% di merchant "
        "mitra dan kenaikan limit bertahap — indikasi risiko rendah (dataset tidak memuat label gagal bayar).",
    "Pembelanja Aktif": "Nilai belanja dan limit tertinggi. Pertahankan dengan program loyalitas "
        "premium, upgrade kartu, dan penawaran eksklusif.",
}


def tampil(fig, wadah=st, height=430, legend_bottom=False, left=70, right=30, top=60, bottom=70):
    """Semua grafik: latar putih, teks gelap, margin lega, tidak ikut tema gelap Streamlit."""
    fig.update_layout(
        template="plotly_white", paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family="Poppins, sans-serif", color="#111111", size=12),
        title=dict(font=dict(color="#111111", size=15), x=0.02),
        height=height, margin=dict(l=left, r=right, t=top, b=100 if legend_bottom else bottom),
    )
    fig.update_xaxes(gridcolor="#eeeeee", tickfont=dict(color="#111111"), title_font=dict(color="#111111"))
    fig.update_yaxes(gridcolor="#eeeeee", tickfont=dict(color="#111111"), title_font=dict(color="#111111"))
    if legend_bottom:
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5,
                                      title_text="", font=dict(color="#111111", size=11)))
    wadah.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


# ------------------------------------------------------------------
# 1. Load & preprocessing (di-cache: hanya dijalankan sekali)
# ------------------------------------------------------------------
@st.cache_data(show_spinner="Memuat dan membersihkan data…")
def load_and_preprocess(path):
    raw = pd.read_csv(path)
    df = raw.drop(columns=["CUST_ID"]).copy()

    mask_nopay = df["MINIMUM_PAYMENTS"].isna() & (df["PAYMENTS"] == 0)
    log = {
        "missing_min_payments": int(df["MINIMUM_PAYMENTS"].isna().sum()),
        "min_payments_nopay": int(mask_nopay.sum()),
        "missing_credit_limit": int(df["CREDIT_LIMIT"].isna().sum()),
        "freq_above_1": int((df["CASH_ADVANCE_FREQUENCY"] > 1).sum()),
        "duplikat": int(raw.duplicated().sum()),
    }
    # (a) MINIMUM_PAYMENTS: nasabah tanpa pembayaran sama sekali (PAYMENTS = 0) -> pembayaran minimum 0
    df.loc[mask_nopay, "MINIMUM_PAYMENTS"] = 0
    # (b) sisa missing value diisi median — median tahan terhadap distribusi yang sangat menceng
    df["MINIMUM_PAYMENTS"] = df["MINIMUM_PAYMENTS"].fillna(df["MINIMUM_PAYMENTS"].median())
    df["CREDIT_LIMIT"] = df["CREDIT_LIMIT"].fillna(df["CREDIT_LIMIT"].median())
    # (c) perbaiki nilai tidak logis: frekuensi seharusnya berada di [0, 1]
    df["CASH_ADVANCE_FREQUENCY"] = df["CASH_ADVANCE_FREQUENCY"].clip(upper=1)
    # (d) log1p SELEKTIF: hanya fitur non-negatif yang menceng kanan (skew > 1), sama dengan notebook
    skew_cols = [c for c in df.columns if df[c].min() >= 0 and df[c].skew() > 1.0]
    df_log = to_log(df, skew_cols)
    # (e) standardisasi
    scaler = StandardScaler().fit(df_log)
    X = scaler.transform(df_log)
    return raw, df, df_log, X, scaler, log, skew_cols


def to_log(frame, skew_cols):
    out = frame.astype(float).copy()
    out[skew_cols] = np.log1p(out[skew_cols])
    return out


@st.cache_resource(show_spinner="Menghitung PCA…")
def fit_pca(X):
    pca_full = PCA(random_state=RANDOM_STATE).fit(X)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp = int(np.argmax(cum >= VAR_THRESHOLD) + 1)
    pca = PCA(n_components=n_comp, random_state=RANDOM_STATE).fit(X)
    return pca_full, pca, n_comp


@st.cache_resource(show_spinner="Membangun dendrogram (Ward linkage)…")
def ward_linkage(Z):
    # Satu kali linkage; jumlah klaster berapa pun cukup "dipotong" dari pohon ini
    return linkage(Z, method="ward")


@st.cache_resource(show_spinner="Melatih model…")
def fit_model(algo, k, Z, _L):
    if algo == "K-Means":
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z)
        labels = model.labels_
        centroids = model.cluster_centers_
    else:
        labels = fcluster(_L, t=k, criterion="maxclust") - 1
        centroids = np.vstack([Z[labels == c].mean(axis=0) for c in range(k)])
    return labels, centroids


@st.cache_data(show_spinner="Menghitung metrik evaluasi untuk k = 2…8…")
def evaluate_k_range(Z, _L, _df):
    rows, segs = [], []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z)
        hc = fcluster(_L, t=k, criterion="maxclust") - 1
        for name, lab in [("K-Means", km.labels_), ("Hierarchical (Ward)", hc)]:
            rows.append({
                "Metode": name, "k": k,
                "Silhouette": silhouette_score(Z, lab),
                "Davies-Bouldin": davies_bouldin_score(Z, lab),
                "Calinski-Harabasz": calinski_harabasz_score(Z, lab),
                "Inertia (WCSS)": km.inertia_ if name == "K-Means" else np.nan,
            })
        segs.append({
            "k": k,
            "Segmen K-Means": ", ".join(sorted(base_name(n) for n in name_clusters(_df, km.labels_).values())),
            "Segmen Hierarchical": ", ".join(sorted(base_name(n) for n in name_clusters(_df, hc).values())),
            "ARI": adjusted_rand_score(km.labels_, hc),
        })
    return pd.DataFrame(rows), pd.DataFrame(segs)


@st.cache_data
def centroid_consistency(Z, labels, centroids):
    """Proporsi nasabah latih yang centroid terdekatnya = klasternya sendiri (dasar fitur simulasi)."""
    d = ((Z[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return float((d.argmin(axis=1) == labels).mean())


@st.cache_data
def final_metrics(Z, labels):
    return {
        "Silhouette": silhouette_score(Z, labels),
        "Davies-Bouldin": davies_bouldin_score(Z, labels),
        "Calinski-Harabasz": calinski_harabasz_score(Z, labels),
    }


def name_clusters(df, labels):
    """Memberi nama segmen berdasarkan median perilaku tiap klaster (aturan bisnis sederhana)."""
    med = df.assign(_c=labels).groupby("_c")[FITUR_PROFIL].median()
    names = {}
    for c, r in med.iterrows():
        if r.CASH_ADVANCE > 100 and r.PURCHASES > 100:
            n = "Pengguna Campuran"
        elif r.CASH_ADVANCE > r.PURCHASES:
            n = "Pengguna Tarik Tunai"
        elif r.PURCHASES_FREQUENCY < 0.3:
            n = "Nasabah Pasif"
        elif r.INSTALLMENTS_PURCHASES > r.ONEOFF_PURCHASES:
            n = "Pembelanja Cicilan"
        else:
            n = "Pembelanja Aktif"
        names[c] = n
    # jika ada nama kembar (mis. k besar), tambahkan nomor
    counts = pd.Series(names).value_counts()
    return {c: (f"{n} ({c})" if counts[n] > 1 else n) for c, n in names.items()}


def base_name(label):
    return label.split(" (")[0]


# ------------------------------------------------------------------
# Data & model
# ------------------------------------------------------------------
try:
    df_raw, df, df_log, X, scaler, prep_log, skew_cols = load_and_preprocess(DATA_PATH)
except FileNotFoundError:
    st.error(f"File `{DATA_PATH.name}` tidak ditemukan. Letakkan dataset di folder yang sama dengan `app.py`.")
    st.stop()

pca_full, pca, n_comp = fit_pca(X)
Z = pca.transform(X)                     # ruang fitur hasil ekstraksi (dipakai untuk clustering)
L = ward_linkage(Z)

st.sidebar.header("Pengaturan model")
algo = st.sidebar.radio("Algoritma", ["K-Means", "Hierarchical (Ward)"])
k = st.sidebar.slider("Jumlah klaster (k)", 2, 8, 4,
                      help="k = 4 dipilih dari kombinasi metrik evaluasi dan interpretasi bisnis (lihat tab Evaluasi).")
st.sidebar.caption(
    f"Pipeline: imputasi → clip frekuensi → log1p selektif ({len(skew_cols)} fitur) → StandardScaler → "
    f"PCA {n_comp} komponen ({pca.explained_variance_ratio_.sum():.1%} variansi) → clustering."
)

labels, centroids = fit_model(algo, k, Z, L)
seg_map = name_clusters(df, labels)
segmen = pd.Series(labels).map(seg_map).values
metr = final_metrics(Z, labels)

df_out = df.copy()
df_out.insert(0, "CUST_ID", df_raw["CUST_ID"])
df_out["Cluster"] = labels
df_out["Segmen"] = segmen
urutan_segmen = [seg_map[c] for c in sorted(seg_map)]
WARNA_SEGMEN = {"Pengguna Tarik Tunai": "#d1495b", "Pengguna Campuran": "#6a4c93", "Nasabah Pasif": "#8d99ae",
                "Pembelanja Cicilan": "#00798c", "Pembelanja Aktif": "#1d4e89"}
warna = {s: (WARNA_SEGMEN[base_name(s)] if s == base_name(s) else PALET[i % len(PALET)])
         for i, s in enumerate(urutan_segmen)}

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.title("Segmentasi Nasabah Kartu Kredit")
st.markdown(
    "Mengelompokkan **8.950 pemegang kartu kredit** berdasarkan perilaku transaksi 6 bulan terakhir "
    "untuk menyusun strategi pemasaran dan manajemen risiko yang berbeda per segmen."
)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Nasabah", f"{len(df):,}".replace(",", "."))
c2.metric("Silhouette ↑", f"{metr['Silhouette']:.3f}")
c3.metric("Davies-Bouldin ↓", f"{metr['Davies-Bouldin']:.3f}")
c4.metric("Calinski-Harabasz ↑", f"{metr['Calinski-Harabasz']:,.0f}")

tabs = st.tabs([
    "Data & EDA", "Preprocessing & PCA", "Evaluasi & pemilihan k",
    "Profil segmen", "K-Means vs Hierarchical", "Simulasi nasabah baru",
])

# ------------------------------------------------------------------
# Tab 1 — Data & EDA
# ------------------------------------------------------------------
with tabs[0]:
    st.subheader("Data mentah")
    st.dataframe(df_raw.head(20), width="stretch")
    with st.expander("Kamus data"):
        st.table(pd.DataFrame.from_dict(DESKRIPSI_FITUR, orient="index", columns=["Arti"]))

    st.subheader("Statistik deskriptif")
    desc = df.describe().T
    desc["skewness"] = df.skew()
    st.dataframe(desc.round(2), width="stretch")

    a, b = st.columns(2)
    with a:
        fitur = st.selectbox("Distribusi fitur", df.columns, index=0)
        skala_log = st.checkbox("Tampilkan setelah log1p", value=False)
        x_plot = df_log[fitur] if skala_log else df[fitur]
        if skala_log and fitur not in skew_cols:
            st.caption(f"`{fitur}` tidak di-log1p (tidak menceng kanan), jadi ditampilkan pada skala asli.")
        fig = px.histogram(x=x_plot, nbins=50, labels={"x": fitur}, color_discrete_sequence=[PALET[0]])
        fig.update_layout(yaxis_title="Jumlah nasabah", bargap=0.05, title="Distribusi fitur")
        tampil(fig, height=430)
        st.caption("Hampir semua fitur nominal sangat menceng kanan, alasan dipakainya transformasi log.")
    with b:
        fig = px.scatter(df, x="CREDIT_LIMIT", y="BALANCE", opacity=0.35, log_x=True, log_y=True,
                         color_discrete_sequence=[PALET[1]], title="Limit kredit vs saldo")
        tampil(fig, height=520)

    st.subheader("Korelasi antar fitur")
    fig = px.imshow(df.corr(), color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto", text_auto=".1f")
    fig.update_traces(textfont_size=9)
    fig.update_xaxes(tickangle=-45, dtick=1)
    fig.update_yaxes(dtick=1)
    tampil(fig, height=720, left=230, right=30, top=30, bottom=220)

# ------------------------------------------------------------------
# Tab 2 — Preprocessing & PCA
# ------------------------------------------------------------------
with tabs[1]:
    st.subheader("Langkah preprocessing")
    st.markdown(f"""
| Langkah | Alasan | Dampak |
|---|---|---|
| Hapus `CUST_ID` | Hanya identitas, bukan perilaku | 17 fitur numerik tersisa |
| `MINIMUM_PAYMENTS` = 0 bila `PAYMENTS` = 0 | Tidak ada pembayaran → tidak ada pembayaran minimum | {prep_log['min_payments_nopay']} dari {prep_log['missing_min_payments']} missing |
| Imputasi median sisa `MINIMUM_PAYMENTS` | Data menceng, median lebih robust | {prep_log['missing_min_payments'] - prep_log['min_payments_nopay']} nilai terisi |
| Imputasi median `CREDIT_LIMIT` | Idem | {prep_log['missing_credit_limit']} nilai terisi |
| Clip `CASH_ADVANCE_FREQUENCY` ≤ 1 | Frekuensi harus di rentang 0–1 | {prep_log['freq_above_1']} nilai diperbaiki |
| `log1p` selektif (skew > 1, nilai ≥ 0) | Meredam skewness & outlier tanpa membuang nasabah; fitur menceng kiri tidak di-log | {len(skew_cols)} dari 17 fitur |
| `StandardScaler` | Algoritma berbasis jarak sensitif terhadap skala | Mean 0, SD 1 |
| Cek duplikat | — | {prep_log['duplikat']} baris duplikat |
""")
    st.caption("Tidak di-log: " + ", ".join(f"`{c}`" for c in df.columns if c not in skew_cols))
    skew_cmp = pd.DataFrame({"Sebelum": df.skew(), "Sesudah log1p": df_log.skew()}).round(2)
    fig = px.bar(skew_cmp.reset_index().melt(id_vars="index"), x="index", y="value", color="variable",
                 barmode="group", color_discrete_sequence=[PALET[1], PALET[2]],
                 labels={"index": "", "value": "Skewness", "variable": ""}, title="Skewness sebelum vs sesudah log1p")
    fig.update_xaxes(tickangle=-45)
    tampil(fig, height=480, legend_bottom=True, bottom=170)

    st.subheader("Ekstraksi fitur dengan PCA")
    ev = pca_full.explained_variance_ratio_
    fig = go.Figure()
    fig.add_bar(x=[f"PC{i+1}" for i in range(len(ev))], y=ev, name="Per komponen", marker_color=PALET[0])
    fig.add_scatter(x=[f"PC{i+1}" for i in range(len(ev))], y=np.cumsum(ev), name="Kumulatif",
                    mode="lines+markers", line_color=PALET[1])
    fig.add_hline(y=VAR_THRESHOLD, line_dash="dash", annotation_text=f"{VAR_THRESHOLD:.0%}")
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Variansi dijelaskan", title="Variansi dijelaskan tiap komponen")
    tampil(fig, height=430, legend_bottom=True)
    st.markdown(f"Dipilih **{n_comp} komponen** yang menjelaskan "
                f"**{pca.explained_variance_ratio_.sum():.1%}** variansi total (17 → {n_comp} dimensi).")

    load = pd.DataFrame(pca.components_[:3].T, index=df.columns, columns=["PC1", "PC2", "PC3"])
    fig = px.imshow(load, color_continuous_scale="RdBu_r", zmin=-0.6, zmax=0.6, aspect="auto",
                    text_auto=".2f", title="Loading 3 komponen utama")
    fig.update_yaxes(dtick=1)
    tampil(fig, height=640, left=230, top=70, bottom=50)
    ev_sel = pca.explained_variance_ratio_
    st.caption(f"PC1 ({ev_sel[0]:.1%}): belanja (+) vs tarik tunai (−). "
               f"PC2 ({ev_sel[1]:.1%}): besarnya saldo dan aktivitas keuangan. "
               f"PC3 ({ev_sel[2]:.1%}): sekali bayar (+) vs cicilan (−).")

# ------------------------------------------------------------------
# Tab 3 — Evaluasi k
# ------------------------------------------------------------------
with tabs[2]:
    ev_df, seg_k = evaluate_k_range(Z, L, df)
    st.subheader("Metode elbow (K-Means)")
    fig = px.line(ev_df[ev_df.Metode == "K-Means"], x="k", y="Inertia (WCSS)", markers=True,
                  color_discrete_sequence=[PALET[0]], title="Elbow K-Means (inertia)")
    tampil(fig, height=400)

    a, b, c = st.columns(3)
    for col, m in zip((a, b, c), ["Silhouette", "Davies-Bouldin", "Calinski-Harabasz"]):
        fig = px.line(ev_df, x="k", y=m, color="Metode", markers=True,
                      color_discrete_sequence=[PALET[0], PALET[1]])
        fig.update_layout(title=m)
        tampil(fig, col, height=450, legend_bottom=True, left=60, right=25)

    st.dataframe(ev_df.pivot(index="k", columns="Metode",
                             values=["Silhouette", "Davies-Bouldin", "Calinski-Harabasz"]).round(3),
                 width="stretch")
    st.markdown("**Segmen yang terbentuk pada tiap k dan kesepakatan kedua metode (ARI)**")
    st.dataframe(seg_k.round(3), width="stretch", hide_index=True)
    st.info(
        "k = 2 memberi Silhouette tertinggi, tetapi hanya memisahkan 'pembelanja' vs 'penarik tunai', terlalu kasar "
        "untuk strategi pemasaran. Silhouette K-Means relatif datar pada k = 3–8, sedangkan Silhouette Hierarchical "
        "turun setelah k = 3. Pada k = 3 kedua metode belum konsisten (segmen berbeda). Pada k = 4 kedua metode "
        "menghasilkan empat jenis segmen yang sama dengan ARI tertinggi di antara k ≥ 3, sehingga k = 4 dipilih. k = 5 (muncul segmen "
        "Pengguna Campuran) adalah alternatif yang wajar, tetapi tidak menaikkan kesepakatan antarmetode. k = 4 bukan optimum metrik internal; ia dipilih demi interpretabilitas segmen."
    )

# ------------------------------------------------------------------
# Tab 4 — Profil segmen
# ------------------------------------------------------------------
with tabs[3]:
    st.subheader(f"{algo}, k = {k}")
    pc_df = pd.DataFrame(Z[:, :2], columns=["PC1", "PC2"]).assign(Segmen=segmen)
    a, b = st.columns([3, 2])
    with a:
        fig = px.scatter(pc_df, x="PC1", y="PC2", color="Segmen", opacity=0.55,
                         category_orders={"Segmen": urutan_segmen}, color_discrete_map=warna,
                         title="Sebaran segmen pada dua komponen utama")
        fig.update_traces(marker_size=4)
        tampil(fig, height=460, legend_bottom=True)
    with b:
        size = df_out["Segmen"].value_counts().reindex(urutan_segmen).reset_index()
        size.columns = ["Segmen", "Jumlah"]
        fig = px.bar(size, x="Jumlah", y="Segmen", orientation="h", color="Segmen",
                     color_discrete_map=warna, text="Jumlah", title="Ukuran segmen")
        fig.update_layout(showlegend=False, yaxis_title="")
        tampil(fig, height=460, left=170)

    st.markdown("**Median karakteristik tiap segmen** (median dipakai karena data sangat skew)")
    prof = df_out.groupby("Segmen")[FITUR_PROFIL].median().reindex(urutan_segmen)
    prof.insert(0, "Jumlah", df_out["Segmen"].value_counts())
    st.dataframe(prof.round(2), width="stretch")

    # heatmap z-score rata-rata (relatif terhadap seluruh nasabah)
    zs = pd.DataFrame(X, columns=df.columns).assign(Segmen=segmen).groupby("Segmen")[FITUR_PROFIL].mean()
    fig = px.imshow(zs.reindex(urutan_segmen), color_continuous_scale="RdBu_r", zmin=-1.5, zmax=1.5,
                    text_auto=".2f", aspect="auto",
                    title="Rata-rata z-score (setelah log)<br><sup>merah = di atas rata-rata, biru = di bawah</sup>")
    tampil(fig, height=480, left=170, top=90, bottom=120)

    st.subheader("Rekomendasi strategi")
    for s in urutan_segmen:
        st.markdown(f"**{s}** — {STRATEGI.get(base_name(s), '')}")

    st.download_button("Unduh data + label segmen (CSV)", df_out.to_csv(index=False).encode(),
                       file_name=f"segmentasi_{algo.split()[0].lower()}_k{k}.csv", mime="text/csv")

# ------------------------------------------------------------------
# Tab 5 — Perbandingan metode
# ------------------------------------------------------------------
with tabs[4]:
    st.subheader(f"Perbandingan pada k = {k}")
    lab_km, _ = fit_model("K-Means", k, Z, L)
    lab_hc, _ = fit_model("Hierarchical (Ward)", k, Z, L)
    m_km, m_hc = final_metrics(Z, lab_km), final_metrics(Z, lab_hc)
    comp = pd.DataFrame({"K-Means": m_km, "Hierarchical (Ward)": m_hc}).T
    comp["Ukuran klaster"] = [str(sorted(np.bincount(lab_km), reverse=True)),
                              str(sorted(np.bincount(lab_hc), reverse=True))]
    st.dataframe(comp.round(3), width="stretch")
    n_km, n_hc = name_clusters(df, lab_km), name_clusters(df, lab_hc)
    seg_km = pd.Series(lab_km).map(n_km).rename("K-Means")
    seg_hc = pd.Series(lab_hc).map(n_hc).rename("Hierarchical")
    ct = pd.crosstab(seg_km, seg_hc)
    urut = list(WARNA_SEGMEN)
    ct = ct.reindex(index=sorted(ct.index, key=lambda s: (urut.index(base_name(s)), s)),
                    columns=sorted(ct.columns, key=lambda s: (urut.index(base_name(s)), s)))
    sama = float((seg_km.map(base_name).values == seg_hc.map(base_name).values).mean())
    m1, m2 = st.columns(2)
    m1.metric("Adjusted Rand Index (kesepakatan kedua metode)", f"{adjusted_rand_score(lab_km, lab_hc):.3f}")
    m2.metric("Nasabah dengan jenis segmen sama", f"{sama:.1%}")

    fig = px.imshow(ct, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                    title="Tabulasi silang anggota segmen")
    tampil(fig, height=460, left=170, bottom=110)
    st.caption("Baris dan kolom diurutkan dengan urutan segmen yang sama; sel diagonal = nasabah yang diberi "
               "segmen sama oleh kedua metode. Sel di luar diagonal adalah nasabah di perbatasan segmen.")

    st.subheader("Dendrogram Ward")
    p_cut = 30
    dn = dendrogram(L, truncate_mode="lastp", p=p_cut, no_plot=True)
    batas = (L[-k, 2] + L[-k + 1, 2]) / 2      # tinggi potong yang menghasilkan k klaster
    fig = go.Figure()
    for xs, ys in zip(dn["icoord"], dn["dcoord"]):
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=PALET[0], width=1.4),
                        hoverinfo="skip", showlegend=False)
    fig.add_hline(y=batas, line_dash="dash", line_color=PALET[1],
                  annotation_text=f"potongan k = {k}", annotation_position="top right")
    fig.update_layout(title=f"Dendrogram Ward ({p_cut} cabang terakhir)",
                      xaxis=dict(showticklabels=False, title="Kelompok nasabah"), yaxis_title="Jarak Ward")
    tampil(fig, height=460)

# ------------------------------------------------------------------
# Tab 6 — Simulasi
# ------------------------------------------------------------------
with tabs[5]:
    st.subheader("Prediksi segmen untuk nasabah baru")
    st.caption("Nasabah baru diproses dengan pipeline yang sama, lalu dimasukkan ke centroid klaster terdekat "
               "(berlaku untuk K-Means maupun Hierarchical). Fitur yang tidak diisi memakai median data latih.")
    konsisten = centroid_consistency(Z, labels, centroids)
    st.caption(f"Validasi aturan centroid terdekat untuk {algo}, k = {k}: {konsisten:.1%} nasabah latih "
               "kembali ke klasternya sendiri bila diperlakukan sebagai nasabah baru.")
    with st.form("form_prediksi"):
        c1, c2, c3 = st.columns(3)
        balance = c1.number_input("Saldo (BALANCE)", 0.0, value=1500.0, step=100.0)
        oneoff = c2.number_input("Belanja sekali bayar (ONEOFF_PURCHASES)", 0.0, value=500.0, step=100.0)
        inst = c3.number_input("Belanja cicilan (INSTALLMENTS_PURCHASES)", 0.0, value=300.0, step=100.0)
        cash = c1.number_input("Tarik tunai (CASH_ADVANCE)", 0.0, value=0.0, step=100.0)
        limit = c2.number_input("Limit kredit (CREDIT_LIMIT)", 50.0, value=4000.0, step=500.0)
        pay = c3.number_input("Total pembayaran (PAYMENTS)", 0.0, value=1200.0, step=100.0)
        pf = c1.slider("Frekuensi belanja (PURCHASES_FREQUENCY)", 0.0, 1.0, 0.5)
        caf = c2.slider("Frekuensi tarik tunai (CASH_ADVANCE_FREQUENCY)", 0.0, 1.0, 0.0)
        prc = c3.slider("Proporsi bayar penuh (PRC_FULL_PAYMENT)", 0.0, 1.0, 0.1)
        submit = st.form_submit_button("Prediksi segmen")

    if submit:
        x_new = df.median().copy()
        x_new.update({
            "BALANCE": balance, "ONEOFF_PURCHASES": oneoff, "INSTALLMENTS_PURCHASES": inst,
            "PURCHASES": oneoff + inst,           # konsisten: total = sekali bayar + cicilan
            "CASH_ADVANCE": cash, "CREDIT_LIMIT": limit, "PAYMENTS": pay,
            "PURCHASES_FREQUENCY": pf, "CASH_ADVANCE_FREQUENCY": caf, "PRC_FULL_PAYMENT": prc,
        })
        if oneoff + inst == 0:                 # tidak belanja → fitur transaksi belanja ikut 0
            for c in ["PURCHASES_TRX", "PURCHASES_FREQUENCY", "ONEOFF_PURCHASES_FREQUENCY",
                      "PURCHASES_INSTALLMENTS_FREQUENCY"]:
                x_new[c] = 0
        elif pf == 0:                           # belanja > 0 tapi frekuensi 0 tidak logis
            x_new["PURCHASES_FREQUENCY"] = df.loc[df["PURCHASES"] > 0, "PURCHASES_FREQUENCY"].median()
            st.warning("Ada nilai belanja tetapi frekuensi belanja 0. Frekuensi diisi median nasabah yang berbelanja "
                       f"({x_new['PURCHASES_FREQUENCY']:.2f}).")
        if cash == 0:
            x_new["CASH_ADVANCE_TRX"] = 0
            x_new["CASH_ADVANCE_FREQUENCY"] = 0
        else:                                   # ada tarik tunai → jumlah transaksi minimal median penarik tunai
            penarik = df[df["CASH_ADVANCE"] > 0]
            x_new["CASH_ADVANCE_TRX"] = penarik["CASH_ADVANCE_TRX"].median()
            if caf == 0:
                x_new["CASH_ADVANCE_FREQUENCY"] = penarik["CASH_ADVANCE_FREQUENCY"].median()
                st.warning("Ada tarik tunai tetapi frekuensi tarik tunai 0. Frekuensi diisi median nasabah yang "
                           f"menarik tunai ({x_new['CASH_ADVANCE_FREQUENCY']:.2f}).")
        if pay == 0:                            # sama dengan aturan preprocessing
            x_new["MINIMUM_PAYMENTS"] = 0
        z_new = pca.transform(scaler.transform(to_log(x_new.to_frame().T[df.columns], skew_cols)))
        dist = np.linalg.norm(centroids - z_new, axis=1)
        c_pred = int(dist.argmin())
        nama = seg_map[c_pred]
        st.success(f"Nasabah ini masuk segmen **{nama}** (klaster {c_pred}).")
        st.markdown(f"Rekomendasi: {STRATEGI.get(base_name(nama), '')}")

        fig = px.scatter(pc_df.sample(3000, random_state=RANDOM_STATE), x="PC1", y="PC2", color="Segmen",
                         opacity=0.3, color_discrete_map=warna, category_orders={"Segmen": urutan_segmen})
        fig.add_scatter(x=[z_new[0, 0]], y=[z_new[0, 1]], mode="markers", name="Nasabah baru",
                        marker=dict(size=18, symbol="star", color="black", line=dict(width=1, color="white")))
        tampil(fig, height=470, legend_bottom=True)

st.divider()
st.caption("Final Project Data Mining dan Visualisasi · Departemen Statistika ITS · "
           "Data: Kaggle — Credit Card Dataset for Clustering (CC0).")
