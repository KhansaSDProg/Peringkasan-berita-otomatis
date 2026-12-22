from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.stats import kruskal, spearmanr

FOLDER = Path(__file__).parent
st.set_page_config(page_title="Dasbor Karhutla", page_icon="🔥", layout="wide")

# ------------------------------------------------------------------ pengaturan tampilan
TEAL, ORANGE, ABU = "#2F8F83", "#EE7B30", "#9AA6A1"
WARNA_FASE = {"La Nina": TEAL, "Netral": ABU, "El Nino": ORANGE}
NAMA_FASE = {"La Nina": "La Niña", "Netral": "Netral", "El Nino": "El Niño"}
LABEL = {
    "oni": "ONI (°C)", "hujan_mm": "Curah hujan (mm/bulan)", "rh_persen": "Kelembapan (%)",
    "cdd_maks": "Hari kering beruntun (hari)", "hari_kering": "Hari kering (hari)",
    "titik_api": "Titik api (VIIRS)", "frp_total": "Total FRP",
    "proporsi_relevan": "Proporsi berita relevan", "n_relevan": "Jumlah berita relevan",
    "bahas_kemarau": "Berita membahas kemarau", "bahas_elnino": "Berita membahas El Niño",
    "bahas_darurat": "Berita membahas darurat", "bahas_asap": "Berita membahas asap",
    "bahas_hujan": "Berita membahas hujan",
}
SISTEM_NAMA = {
    "acak": "Acak (pembanding)", "lexrank_tfidf": "LexRank + TF-IDF", "textrank_tfidf": "TextRank + TF-IDF",
    "centroid_tfidf": "Centroid + TF-IDF", "lexrank_w2v": "LexRank + Word2Vec",
    "textrank_w2v": "TextRank + Word2Vec", "centroid_w2v": "Centroid + Word2Vec",
    "textrank_sbert": "TextRank + SBERT",
}
IKLIM = ["hujan_mm", "rh_persen", "cdd_maks", "oni"]


def lab(c):
    if c.startswith("proporsi_topik_"):
        return "Topik: " + c.replace("proporsi_topik_", "").replace("_", " ")
    return LABEL.get(c, c)


@st.cache_data
def muat(nama):
    p = FOLDER / nama
    return pd.read_csv(p) if p.exists() else None


def butuh(df, nama, skrip):
    if df is None:
        st.info(f"Berkas **{nama}** belum ada di folder ini. Jalankan skrip **{skrip}** lebih dulu.")
        return False
    return True


def tafsir(rho):
    a = abs(rho)
    kuat = ("sangat kuat" if a >= .8 else "kuat" if a >= .6 else "sedang" if a >= .4
            else "lemah" if a >= .2 else "hampir tidak ada")
    if a < .2:
        return "Hubungan hampir tidak ada."
    arah = "naik bersama (searah)" if rho > 0 else "berlawanan arah (satu naik, satunya turun)"
    return f"Hubungan **{kuat}**, {arah}."


def anomali(df):
    """Buang pola musim: nilai dikurangi rata-rata bulan kalendernya (kecuali ONI)."""
    a = df.copy()
    kal = a["bulan"].str[5:7]
    for c in a.columns:
        if c in ("bulan", "fase", "oni", "tanggal") or not pd.api.types.is_numeric_dtype(a[c]):
            continue
        a[c] = a[c] - a.groupby(kal)[c].transform("mean")
    return a


def korelasi(df, x, y, lag):
    d = pd.DataFrame({"x": df[x].shift(lag), "y": df[y], "fase": df["fase"], "bulan": df["bulan"]}).dropna(
        subset=["x", "y"])
    if len(d) < 10 or d["x"].nunique() < 3 or d["y"].nunique() < 3:
        return d, np.nan, np.nan
    r, p = spearmanr(d["x"], d["y"])
    return d, r, p


# ------------------------------------------------------------------ data utama
RAW = muat("tabel_bulanan.csv")
if RAW is None:
    st.error("File **tabel_bulanan.csv** tidak ditemukan. Letakkan dashboard.py di folder yang sama "
             "dengan file CSV hasil skripmu, lalu jalankan ulang.")
    st.stop()
RAW = RAW.copy()
RAW["bulan"] = RAW["bulan"].astype(str)
RAW = RAW[RAW["titik_api"].notna()].reset_index(drop=True)   # bulan terakhir yang belum lengkap dibuang
RAW["fase"] = RAW["fase"].where(RAW["fase"].notna(), None)

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🔥 Dasbor Karhutla")
st.sidebar.caption("Peringkasan otomatis berita karhutla dan kaitannya dengan kelembapan, curah hujan, dan ONI.")
bulan_list = RAW["bulan"].tolist()
awal, akhir = st.sidebar.select_slider("Rentang bulan", options=bulan_list, value=(bulan_list[0], bulan_list[-1]))
skala_log = st.sidebar.checkbox("Skala log untuk titik api", value=True,
                                help="Titik api berbeda sangat jauh antar bulan; skala log membuat bulan sepi tetap terlihat.")
T = RAW[(RAW["bulan"] >= awal) & (RAW["bulan"] <= akhir)].reset_index(drop=True)

st.sidebar.markdown("---")
st.sidebar.markdown("**Status berkas**")
BERKAS = ["ringkasan_bulanan.csv", "metrik_sistem.csv", "hasil_penilaian_sistem.csv", "hasil_penilaian_uji.csv",
          "hasil_kesepakatan.csv", "hasil_fase.csv", "hasil_korelasi.csv", "hasil_tfidf_prediksi.csv",
          "hasil_lokasi_triwulan.csv", "hasil_lokasi_uji.csv", "titik_api_provinsi.csv"]
for b in BERKAS:
    st.sidebar.write(("✅ " if (FOLDER / b).exists() else "⬜ ") + b)

st.title("Berita karhutla, iklim, dan titik api")
st.caption(f"Data {awal} sampai {akhir} ({len(T)} bulan). Semua hasil adalah **keterkaitan**, bukan sebab-akibat.")

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📊 Gambaran umum", "📰 Baca ringkasan bulanan", "⚖️ Bandingkan metode", "🌧️ Iklim dan titik api",
    "🔮 Prediksi dari teks", "📍 Lokasi", "ℹ️ Panduan dan batasan"])

# ================================================================== 1. GAMBARAN UMUM
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Bulan dianalisis", len(T))
    c2.metric("Berita relevan", f"{int(T['n_relevan'].sum()):,}".replace(",", "."))
    c3.metric("Total titik api", f"{int(T['titik_api'].sum()):,}".replace(",", "."))
    puncak = T.loc[T["titik_api"].idxmax()]
    c4.metric("Puncak titik api", puncak["bulan"], f"{int(puncak['titik_api']):,} titik".replace(",", "."),
              delta_color="off")

    st.markdown("#### Perjalanan waktu")
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=("Titik api (VIIRS)", "Curah hujan (mm/bulan)",
                                        "Proporsi berita relevan", "ONI (warna = fase ENSO)"))
    fig.add_trace(go.Scatter(x=T["bulan"], y=T["titik_api"], mode="lines+markers", line=dict(color=ORANGE),
                             name="Titik api"), 1, 1)
    fig.add_trace(go.Scatter(x=T["bulan"], y=T["hujan_mm"], mode="lines", line=dict(color=TEAL),
                             name="Hujan"), 2, 1)
    fig.add_trace(go.Scatter(x=T["bulan"], y=T["proporsi_relevan"], mode="lines", line=dict(color="#555"),
                             name="Berita relevan"), 3, 1)
    warna = [WARNA_FASE.get(f, "#cccccc") for f in T["fase"]]
    fig.add_trace(go.Bar(x=T["bulan"], y=T["oni"], marker_color=warna, name="ONI"), 4, 1)
    if skala_log:
        fig.update_yaxes(type="log", row=1, col=1)
    fig.update_layout(height=760, showlegend=False, margin=dict(t=40, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("🟧 El Niño (ONI ≥ +0,5)   ⬜ Netral   🟩 La Niña (ONI ≤ −0,5). Bulan tanpa batang ONI belum punya data ONI.")

    st.markdown("#### Topik berita per bulan")
    topik = [c for c in T.columns if c.startswith("proporsi_topik_")]
    if topik:
        pilih = st.multiselect("Pilih topik", topik, default=[t for t in topik if any(
            k in t for k in ("pantau", "pencegahan", "kemarau"))], format_func=lab)
        if pilih:
            f2 = px.line(T, x="bulan", y=pilih, labels={"value": "Proporsi berita", "bulan": "", "variable": "Topik"})
            f2.for_each_trace(lambda t: t.update(name=lab(t.name)))
            f2.update_layout(height=340, margin=dict(t=10, b=10), legend_title_text="")
            st.plotly_chart(f2, width="stretch")
    with st.expander("Lihat tabel bulanan"):
        st.dataframe(T, width="stretch", hide_index=True)
        st.download_button("Unduh tabel (CSV)", T.to_csv(index=False).encode("utf-8"), "tabel_bulanan_terpilih.csv")

# ================================================================== 2. RINGKASAN BULANAN
with tab2:
    H = muat("ringkasan_bulanan.csv")
    if butuh(H, "ringkasan_bulanan.csv", "ringkas 2_bulan.py"):
        st.markdown("Pilih satu bulan, lalu bandingkan ringkasan 5 kalimat dari beberapa sistem. "
                    "Sistem **Acak** memilih kalimat sembarang, sebagai pembanding.")
        bln_ada = sorted(set(H["bulan"]) & set(T["bulan"]))
        if not bln_ada:
            st.warning("Tidak ada ringkasan pada rentang bulan yang dipilih di sidebar.")
        else:
            a1, a2 = st.columns([1, 3])
            bln = a1.selectbox("Bulan", bln_ada, index=len(bln_ada) // 2)
            sis_ada = [s for s in SISTEM_NAMA if s in set(H["sistem"])] + sorted(set(H["sistem"]) - set(SISTEM_NAMA))
            default = [s for s in ("lexrank_tfidf", "acak") if s in sis_ada] or sis_ada[:2]
            sis = a2.multiselect("Sistem yang dibandingkan", sis_ada, default=default,
                                 format_func=lambda s: SISTEM_NAMA.get(s, s))
            r = T[T["bulan"] == bln].iloc[0]
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Titik api", f"{int(r['titik_api']):,}".replace(",", "."))
            m2.metric("Curah hujan", f"{r['hujan_mm']:.0f} mm")
            m3.metric("Kelembapan", f"{r['rh_persen']:.1f} %")
            m4.metric("ONI", "-" if pd.isna(r["oni"]) else f"{r['oni']:+.2f}")
            m5.metric("Fase ENSO", NAMA_FASE.get(r["fase"], "belum ada"))
            if sis:
                kol = st.columns(len(sis))
                for k, s in zip(kol, sis):
                    isi = H[(H["bulan"] == bln) & (H["sistem"] == s)]["ringkasan"]
                    k.markdown(f"**{SISTEM_NAMA.get(s, s)}**")
                    k.info(isi.iloc[0] if len(isi) else "(tidak ada ringkasan)")
            n_art = H[H["bulan"] == bln]["n_artikel"].iloc[0] if "n_artikel" in H else None
            if n_art is not None:
                st.caption(f"Ringkasan disusun dari {n_art} artikel pada bulan {bln} "
                           f"(paling banyak 30 artikel acak per bulan).")

# ================================================================== 3. BANDINGKAN METODE
with tab3:
    st.markdown("Empat sistem dinilai buta oleh tiga penilai (skala 1–5) pada 12 bulan terpilih.")
    S = muat("hasil_penilaian_sistem.csv")
    if butuh(S, "hasil_penilaian_sistem.csv", "penilaian.py"):
        S = S.copy()
        S["Sistem"] = S["sistem"].map(lambda s: SISTEM_NAMA.get(s, s))
        L = S.melt(id_vars="Sistem", value_vars=[c for c in ("informatif", "koheren", "fakta") if c in S],
                   var_name="Aspek", value_name="Skor")
        f = px.bar(L, x="Sistem", y="Skor", color="Aspek", barmode="group",
                   color_discrete_sequence=[TEAL, ORANGE, ABU], range_y=[0, 5])
        f.update_layout(height=380, margin=dict(t=10, b=10))
        st.plotly_chart(f, width="stretch")
        if "skor" in S:
            best = S.sort_values("skor", ascending=False).iloc[0]
            st.success(f"Skor rata-rata tertinggi: **{best['Sistem']}** ({best['skor']:.2f} dari 5).")
        U = muat("hasil_penilaian_uji.csv")
        if U is not None:
            st.markdown("##### Apakah bedanya nyata? (uji Wilcoxon berpasangan, n = 12 bulan)")
            U = U.copy()
            U["sistem_1"] = U["sistem_1"].map(lambda s: SISTEM_NAMA.get(s, s))
            U["sistem_2"] = U["sistem_2"].map(lambda s: SISTEM_NAMA.get(s, s))
            U["Nyata?"] = np.where(U["p_wilcoxon"] < 0.05, "ya (p < 0,05)", "belum")
            st.dataframe(U.rename(columns={"sistem_1": "Sistem 1", "sistem_2": "Sistem 2",
                                           "selisih_rata2": "Selisih skor", "p_wilcoxon": "p"}),
                         width="stretch", hide_index=True)
            st.caption("Dengan hanya 12 bulan, uji ini lemah: baca sebagai arah, bukan bukti pasti.")
    M = muat("metrik_sistem.csv")
    if M is not None:
        st.markdown("##### Metrik otomatis (rata-rata seluruh bulan, makin besar makin baik)")
        M = M.copy()
        M.columns = ["sistem"] + list(M.columns[1:])
        M["Sistem"] = M["sistem"].map(lambda s: SISTEM_NAMA.get(s, s))
        kolom = [c for c in ("cakupan_provinsi", "cakupan_kata", "kepadatan_fakta") if c in M]
        if kolom:
            L2 = M.melt(id_vars="Sistem", value_vars=kolom, var_name="Metrik", value_name="Nilai")
            f2 = px.bar(L2, x="Sistem", y="Nilai", color="Metrik", barmode="group",
                        color_discrete_sequence=[TEAL, ORANGE, ABU])
            f2.update_layout(height=380, margin=dict(t=10, b=10))
            st.plotly_chart(f2, width="stretch")
            st.caption("Cakupan provinsi: provinsi yang banyak diberitakan muncul di ringkasan. Cakupan kata: kata "
                       "yang tersebar di banyak artikel muncul di ringkasan. Kepadatan fakta: kalimat yang memuat "
                       "luas lahan atau nama provinsi.")
    K = muat("hasil_kesepakatan.csv")
    if K is not None:
        with st.expander("Kesepakatan antar penilai"):
            st.dataframe(K, width="stretch", hide_index=True)
            st.caption("Kappa berbobot 0,4–0,6 = sedang; 0,6–0,8 = baik. Aspek fakta paling rendah.")

# ================================================================== 4. IKLIM DAN TITIK API
with tab4:
    st.markdown("Pilih dua variabel, lalu lihat apakah keduanya bergerak bersama. "
                "Korelasi **Spearman (ρ)** berkisar −1 sampai +1; makin jauh dari 0, makin kuat.")
    TEKS = [c for c in RAW.columns if c.startswith(("proporsi_", "bahas_")) and c != "proporsi_topik_campuran"]
    opsi_y = ["titik_api"] + [c for c in TEKS if c != "proporsi_topik_campuran"]
    opsi_x = IKLIM + ["titik_api"]
    k1, k2, k3, k4 = st.columns([2, 2, 1, 1])
    x = k1.selectbox("Variabel pertama (x, mendahului)", opsi_x, format_func=lab, index=0)
    y = k2.selectbox("Variabel kedua (y)", [o for o in opsi_y if o != x], format_func=lab)
    lag = k3.slider("Jeda (bulan)", 0, 3, 0, help="Jeda 2 berarti x pada bulan t−2 dibandingkan dengan y pada bulan t.")
    pakai_anom = k4.checkbox("Buang pola musim", value=False,
                             help="Nilai dikurangi rata-rata bulan kalendernya, supaya musim kemarau tidak ikut terhitung.")
    sumber = anomali(T) if pakai_anom else T
    d, r, p = korelasi(sumber, x, y, lag)
    if np.isnan(r):
        st.warning("Data tidak cukup untuk menghitung korelasi pada pilihan ini.")
    else:
        g1, g2 = st.columns([3, 2])
        with g1:
            fs = px.scatter(d, x="x", y="y", color=d["fase"].map(NAMA_FASE).fillna("Belum ada ONI"),
                            hover_data=["bulan"], labels={"x": lab(x) + (f" (t−{lag})" if lag else ""), "y": lab(y)},
                            color_discrete_map={"La Niña": TEAL, "Netral": ABU, "El Niño": ORANGE,
                                                "Belum ada ONI": "#bbbbbb"})
            if y == "titik_api" and skala_log and not pakai_anom and (d["y"] > 0).all():
                fs.update_yaxes(type="log")
            fs.update_layout(height=400, margin=dict(t=10, b=10), legend_title_text="Fase ENSO")
            st.plotly_chart(fs, width="stretch")
        with g2:
            st.metric("Korelasi Spearman (ρ)", f"{r:+.2f}")
            st.write(tafsir(r))
            st.caption(f"n = {len(d)} bulan, p = {p:.4f}. Nilai p ini belum dikoreksi untuk banyak uji; "
                       "lihat tabel hasil_korelasi.csv (kolom q_BH) untuk yang sudah dikoreksi.")
            rho_lag = [korelasi(sumber, x, y, L)[1] for L in range(4)]
            fb = go.Figure(go.Bar(x=[f"jeda {L}" for L in range(4)], y=rho_lag,
                                  marker_color=[ORANGE if v > 0 else TEAL for v in rho_lag]))
            fb.update_layout(height=250, margin=dict(t=30, b=10), yaxis_range=[-1, 1],
                             title="ρ pada jeda 0–3 bulan", title_font_size=13)
            st.plotly_chart(fb, width="stretch")

    st.markdown("---")
    st.markdown("#### Apakah berbeda antar fase ENSO?")
    v = st.selectbox("Variabel", ["titik_api", "hujan_mm", "rh_persen", "cdd_maks"] + TEKS, format_func=lab, key="vf")
    df_f = T[T["oni"].notna()].copy()
    df_f["Fase"] = df_f["fase"].map(NAMA_FASE)
    grup = [g[v].dropna() for _, g in df_f.groupby("Fase") if g[v].notna().sum() >= 3]
    if len(grup) >= 2:
        pk = kruskal(*grup).pvalue
        fb2 = px.box(df_f, x="Fase", y=v, color="Fase", points="all",
                     category_orders={"Fase": ["La Niña", "Netral", "El Niño"]},
                     color_discrete_map={"La Niña": TEAL, "Netral": ABU, "El Niño": ORANGE},
                     labels={v: lab(v)})
        if v == "titik_api" and skala_log:
            fb2.update_yaxes(type="log")
        fb2.update_layout(height=380, showlegend=False, margin=dict(t=10, b=10))
        st.plotly_chart(fb2, width="stretch")
        st.write(f"Uji Kruskal-Wallis: **p = {pk:.3f}** → " +
                 ("ada perbedaan antar fase." if pk < 0.05 else "perbedaan antar fase belum nyata."))
    with st.expander("Tabel hasil lengkap dari skrip analisis (sudah dikoreksi Benjamini-Hochberg)"):
        HF, HK = muat("hasil_fase.csv"), muat("hasil_korelasi.csv")
        if HF is not None:
            st.markdown("**Perbedaan antar fase (hasil_fase.csv)**")
            st.dataframe(HF, width="stretch", hide_index=True)
        if HK is not None:
            st.markdown("**Korelasi (hasil_korelasi.csv), 40 baris terkuat**")
            st.dataframe(HK.reindex(HK["rho"].abs().sort_values(ascending=False).index).head(40),
                         width="stretch", hide_index=True)
        if HF is None and HK is None:
            st.info("hasil_fase.csv dan hasil_korelasi.csv belum ada. Jalankan analisis.py.")

# ================================================================== 5. PREDIKSI DARI TEKS
with tab5:
    st.markdown("Apakah **teks berita sebulan** membantu menebak iklim dan titik api, dibanding tebakan musiman "
                "(rata-rata bulan kalender)? Ukurannya penurunan galat RMSE; makin besar makin baik.")
    P = muat("hasil_tfidf_prediksi.csv")
    if butuh(P, "hasil_tfidf_prediksi.csv", "tfidf_iklim.py"):
        P = P.copy()
        nama = {"oni": "ONI", "hujan_mm": "Curah hujan", "rh_persen": "Kelembapan", "titik_api": "Titik api"}
        P["Target"] = P["target"].map(lambda t: nama.get(t, t))
        kol = "perbaikan_RMSE_%"
        fp = px.bar(P.sort_values(kol, ascending=False), x="Target", y=kol, text=kol,
                    color_discrete_sequence=[ORANGE], labels={kol: "Penurunan RMSE (%)"})
        fp.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fp.update_layout(height=380, margin=dict(t=10, b=10))
        st.plotly_chart(fp, width="stretch")
        st.caption("Uji permutasi (200 kali) memberi p minimum 1/201 ≈ 0,005. R² masih negatif, jadi ini "
                   "bukti bahwa teks memuat informasi iklim, bukan model prediksi siap pakai.")
        with st.expander("Tabel lengkap"):
            st.dataframe(P.drop(columns=["Target"]), width="stretch", hide_index=True)
    W = muat("hasil_tfidf_kata.csv")
    if W is not None:
        st.markdown("##### Kata yang berkorelasi dengan iklim (hasil_tfidf_kata.csv)")
        w1, w2 = st.columns(2)
        tg = w1.selectbox("Target", sorted(W["target"].unique()), format_func=lambda t: lab(t))
        lg = w2.selectbox("Jeda (bulan)", sorted(W["lag_bulan"].unique()))
        Wf = W[(W["target"] == tg) & (W["lag_bulan"] == lg)].sort_values("rho")
        tampil = pd.concat([Wf.head(10), Wf.tail(10)])
        fw = px.bar(tampil, x="rho", y="kata", orientation="h", color="rho",
                    color_continuous_scale=[TEAL, "#eeeeee", ORANGE], range_color=[-1, 1])
        fw.update_layout(height=520, margin=dict(t=10, b=10), coloraxis_showscale=False,
                         yaxis=dict(categoryorder="total ascending"))
        st.plotly_chart(fw, width="stretch")
        st.caption("Kata di atas hanya kandidat. Yang sah adalah yang q_BH < 0,05 di tabel.")

# ================================================================== 6. LOKASI
with tab6:
    st.markdown("Apakah berita sebuah provinsi mengikuti titik api di provinsi itu? "
                "Data dikelompokkan per provinsi dan per triwulan.")


    def grafik_provinsi(df, kunci):
        kp = next((c for c in df.columns if "provinsi" in c.lower()), None)
        kw = next((c for c in df.columns if "triwulan" in c.lower() or c.lower() == "bulan"), None)
        angka = [c for c in df.select_dtypes("number").columns if c != kw]
        if not (kp and kw and angka):
            st.dataframe(df, width="stretch", hide_index=True)
            return
        yv = st.selectbox("Ukuran yang ditampilkan", angka, key=kunci)
        fl = px.line(df, x=kw, y=yv, color=kp, markers=True)
        fl.update_layout(height=420, margin=dict(t=10, b=10), legend_title_text="Provinsi")
        st.plotly_chart(fl, width="stretch")


    LT = muat("hasil_lokasi_triwulan.csv")
    if butuh(LT, "hasil_lokasi_triwulan.csv", "lokasi match.py"):
        grafik_provinsi(LT, "lok1")
        with st.expander("Lihat tabel"):
            st.dataframe(LT, width="stretch", hide_index=True)
    LU = muat("hasil_lokasi_uji.csv")
    if LU is not None:
        st.markdown("##### Hasil uji (hasil_lokasi_uji.csv)")
        st.dataframe(LU, width="stretch", hide_index=True)
        st.caption("Berita mengikuti titik api tiap provinsi, tetapi tidak cukup untuk menunjuk satu "
                   "provinsi dengan titik api terbanyak.")
    TP = muat("titik_api_provinsi.csv")
    if TP is not None:
        with st.expander("Titik api per provinsi (titik_api_provinsi.csv)"):
            grafik_provinsi(TP, "lok2")