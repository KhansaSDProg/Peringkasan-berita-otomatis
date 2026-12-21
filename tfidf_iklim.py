import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
SEED = 42
MIN_ARTIKEL = 5          # bulan dengan artikel relevan lebih sedikit dibuang (teksnya terlalu tipis)
MIN_DF = 5               # kata harus muncul di >= 5 bulan
LAG_KATA = [0, 1]        # iklim mendahului teks sebanyak 0 atau 1 bulan
N_PERMUTASI = 200
TARGET = {                # nama kolom -> (label, ubah dengan log1p?)
    "oni": ("ONI", False),
    "hujan_mm": ("Curah hujan", False),
    "rh_persen": ("Kelembapan", False),
    "titik_api": ("Titik api", True),
}


def bh(p):
    p = np.asarray(p)
    o = np.argsort(p)
    q = np.empty(len(p))
    m, pre = len(p), 1.0
    for r, i in zip(range(m, 0, -1), o[::-1]):
        pre = min(pre, p[i] * m / r)
        q[i] = pre
    return q


def siapkan():
    b = pd.read_csv("berita_olah.csv")
    b = b[b["isi_olah"].notna()]
    dok = b.groupby("bulan").agg(teks=("isi_olah", " ".join), n=("isi_olah", "size")).reset_index()
    T = pd.read_csv("tabel_bulanan.csv")
    d = dok.merge(T, on="bulan", how="inner")
    d = d[d["n"] >= MIN_ARTIKEL].sort_values("bulan").reset_index(drop=True)
    for k, (_, lg) in TARGET.items():
        if lg:
            d[k] = np.log1p(d[k])
    d["kal"] = d["bulan"].str[5:7]
    print(f"Dokumen bulanan: {len(d)} bulan (>= {MIN_ARTIKEL} artikel), {d['bulan'].iloc[0]} s.d. {d['bulan'].iloc[-1]}")
    return d


def vektor(teks_latih, teks_uji=None):
    v = TfidfVectorizer(sublinear_tf=True, min_df=MIN_DF, max_df=0.8, ngram_range=(1, 2))
    X = v.fit_transform(teks_latih)
    return v, X, (v.transform(teks_uji) if teks_uji is not None else None)


def bagian_kata(d):
    print("\n--- A. Kata TF-IDF bulanan yang berkorelasi dengan iklim ---")
    v, X, _ = vektor(d["teks"])
    kata = np.array(v.get_feature_names_out())
    X = X.toarray()
    baris = []
    for k, (nama, _) in TARGET.items():
        for lag in LAG_KATA:
            y = d[k].shift(lag)            # iklim bulan t-lag  vs teks bulan t
            ok = y.notna().values
            if ok.sum() < 24:
                continue
            for j, w in enumerate(kata):
                r, p = spearmanr(X[ok, j], y[ok])
                if np.isfinite(r):
                    baris.append({"target": k, "lag_bulan": lag, "kata": w, "rho": r, "p": p, "n": int(ok.sum())})
    H = pd.DataFrame(baris)
    H["q_BH"] = H.groupby(["target", "lag_bulan"])["p"].transform(lambda s: bh(s.values))
    H[["rho", "p", "q_BH"]] = H[["rho", "p", "q_BH"]].round(4)
    H.to_csv("hasil_tfidf_kata.csv", index=False)
    print(f"{len(kata)} kata/bigram diuji; {int((H['q_BH'] < 0.05).sum())} pasangan q_BH < 0,05")
    for k, (nama, _) in TARGET.items():
        g = H[(H["target"] == k) & (H["lag_bulan"] == 0)].sort_values("rho")
        if g.empty:
            continue
        neg = ", ".join(g.head(6)["kata"])
        pos = ", ".join(g.tail(6)["kata"][::-1])
        print(f"  {nama:12s} naik bersama kata: {pos}")
        print(f"  {'':12s} turun bersama kata: {neg}")
    print("  (kata di atas hanya kandidat; yang sah adalah yang q_BH < 0,05 di hasil_tfidf_kata.csv)")


def lipat_waktu(d, k):
    y = d[k].values.astype(float)
    ok = ~np.isnan(y)
    idx = np.where(ok)[0]
    n_uji = 6
    sp = TimeSeriesSplit(n_splits=max(2, (len(idx) - 30) // n_uji), test_size=n_uji, gap=1)
    return idx, sp


def prediksi(d, k, X):
    """Kembalikan: aktual, tebakan musim, tebakan musim+teks (hanya untuk bulan uji).
    X = matriks TF-IDF bulanan (dihitung sekali; IDF memakai semua bulan, tanpa melihat nilai iklim)."""
    idx, sp = lipat_waktu(d, k)
    y, kal = d[k].values.astype(float), d["kal"].values
    hasil = {"i": [], "aktual": [], "musim": [], "teks": []}
    for tr, te in sp.split(idx):
        tr, te = idx[tr], idx[te]
        rata = pd.Series(y[tr]).groupby(kal[tr]).mean()
        mu = pd.Series(kal).map(rata).fillna(y[tr].mean()).values
        sisa = y[tr] - mu[tr]
        m = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(X[tr], sisa)
        Xte = X[te]
        hasil["i"] += list(te)
        hasil["aktual"] += list(y[te])
        hasil["musim"] += list(mu[te])
        hasil["teks"] += list(mu[te] + m.predict(Xte))
    return {a: np.array(b) for a, b in hasil.items()}


def skor(h):
    a, m, t = h["aktual"], h["musim"], h["teks"]
    sse = lambda p: ((a - p) ** 2).sum()
    return {"n_uji": len(a),
            "rho_musim": spearmanr(a, m)[0], "rho_musim+teks": spearmanr(a, t)[0],
            "R2_musim": 1 - sse(m) / ((a - a.mean()) ** 2).sum(),
            "R2_musim+teks": 1 - sse(t) / ((a - a.mean()) ** 2).sum(),
            "RMSE_musim": np.sqrt(sse(m) / len(a)), "RMSE_musim+teks": np.sqrt(sse(t) / len(a)),
            "perbaikan_RMSE_%": 100 * (1 - np.sqrt(sse(t) / sse(m)))}


def bagian_prediksi(d):
    print("\n--- B. Memprediksi iklim dari teks (validasi urutan waktu) ---")
    rng = np.random.default_rng(SEED)
    _, X, _ = vektor(d["teks"])
    X = X.toarray()
    baris, simpan = [], {}
    for k, (nama, lg) in TARGET.items():
        if d[k].notna().sum() < 40:
            print(f"  {nama}: data terlalu sedikit, dilewati")
            continue
        h = prediksi(d, k, X)
        s = skor(h)
        # uji permutasi: acak urutan teks antar bulan -> apakah perbaikan RMSE bisa muncul kebetulan?
        nol = []
        for _ in range(N_PERMUTASI):
            Xp = X.copy()
            idx = np.where(d[k].notna())[0]
            Xp[idx] = X[rng.permutation(idx)]          # acak teks antar bulan, iklim tetap
            nol.append(skor(prediksi(d, k, Xp))["perbaikan_RMSE_%"])
        p = (1 + np.sum(np.array(nol) >= s["perbaikan_RMSE_%"])) / (1 + N_PERMUTASI)
        s.update({"target": k, "p_permutasi": p})
        baris.append(s)
        simpan[k] = h
    R = pd.DataFrame(baris).set_index("target")
    R["q_BH"] = bh(R["p_permutasi"].values)
    R = R.round(3)
    R.to_csv("hasil_tfidf_prediksi.csv")
    print(R[["n_uji", "rho_musim", "rho_musim+teks", "R2_musim", "R2_musim+teks",
             "perbaikan_RMSE_%", "p_permutasi", "q_BH"]].to_string())
    print("  rho/R2 dihitung pada bulan uji saja (belum dilihat model). 'musim' = tebakan rata-rata bulan kalender.")
    print("  perbaikan_RMSE_% > 0 dan q_BH < 0,05 berarti teks memuat informasi iklim di luar pola musim.")
    return simpan


def bagian_grafik(d, simpan):
    if not simpan:
        return
    fig, ax = plt.subplots(len(simpan), 1, figsize=(10, 2.2 * len(simpan)), sharex=False)
    for a, (k, h) in zip(np.atleast_1d(ax), simpan.items()):
        o = np.argsort(h["i"])
        x = d["bulan"].values[h["i"][o]]
        a.plot(x, h["aktual"][o], "k-", lw=1.5, label="aktual")
        a.plot(x, h["musim"][o], "--", color="gray", lw=1, label="tebakan musim")
        a.plot(x, h["teks"][o], "-", color="tab:red", lw=1.2, label="musim + teks")
        a.set_ylabel(TARGET[k][0], fontsize=8)
        a.tick_params(labelsize=7)
        a.set_xticks(range(0, len(x), max(1, len(x) // 10)))
        a.set_xticklabels(x[::max(1, len(x) // 10)], rotation=45, fontsize=7)
    np.atleast_1d(ax)[0].legend(fontsize=7, ncol=3)
    plt.tight_layout()
    plt.savefig("grafik_tfidf.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    D = siapkan()
    bagian_kata(D)
    S = bagian_prediksi(D)
    bagian_grafik(D, S)
    print("\nTersimpan: hasil_tfidf_kata.csv, hasil_tfidf_prediksi.csv, grafik_tfidf.png")