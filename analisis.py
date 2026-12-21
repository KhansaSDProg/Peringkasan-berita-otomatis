import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
RAW = pd.read_csv("tabel_bulanan.csv")
T = RAW.copy()
IKLIM = ["oni", "hujan_mm", "rh_persen", "cdd_maks"]
TEKS = [c for c in RAW.columns if c.startswith(("proporsi_", "bahas_")) and c != "proporsi_topik_campuran"]
LAG = [0, 1, 2, 3]
MIN_N = 24


def bh(p):
    """Koreksi Benjamini-Hochberg (kontrol salah temuan akibat banyak uji)."""
    p = np.asarray(p)
    urut = np.argsort(p)
    q = np.empty_like(p, dtype=float)
    n = len(p)
    pre = 1.0
    for rank, i in zip(range(n, 0, -1), urut[::-1]):
        pre = min(pre, p[i] * n / rank)
        q[i] = pre
    return q


def anomali(df):
    """Kurangi rata-rata bulan kalender (Jan, Feb, ...) dari tiap variabel numerik, kecuali ONI."""
    a = df.copy()
    kal = a["bulan"].str[5:7]
    for c in a.columns:
        if c in ("bulan", "fase", "oni") or not pd.api.types.is_numeric_dtype(a[c]):
            continue
        a[c] = a[c] - a.groupby(kal)[c].transform("mean")
    return a


def bagian_fase(tag=""):
    d = T[T["oni"].notna()]
    print(f"--- A. Perbandingan fase ENSO ({len(d)} bulan ber-ONI) ---")
    print("Bulan per fase:", d["fase"].value_counts().to_dict())
    baris = []
    for v in ["hujan_mm", "rh_persen", "cdd_maks", "titik_api"] + TEKS:
        if v not in d or d[v].nunique() < 3:
            continue
        grup = {f: g[v].dropna() for f, g in d.groupby("fase")}
        grup = {f: s for f, s in grup.items() if len(s) >= 3}
        if len(grup) < 2:
            continue
        p = kruskal(*grup.values()).pvalue
        baris.append({"variabel": v, **{f"rata2_{f}": round(s.mean(), 3) for f, s in grup.items()},
                      "p_kruskal": round(p, 4)})
    H = pd.DataFrame(baris)
    H["q_BH"] = bh(H["p_kruskal"].values).round(4)
    H.to_csv(f"hasil_fase{tag}.csv", index=False)
    print(H.to_string(index=False))
    print("(q_BH < 0,05 = beda antar fase tetap nyata setelah koreksi banyak uji)\n")


def korelasi(x_nama, y_nama, lag):
    dd = pd.DataFrame({"x": T[x_nama].shift(lag), "y": T[y_nama]}).dropna()
    if len(dd) < MIN_N or dd["x"].nunique() < 3 or dd["y"].nunique() < 3:
        return None
    r, p = spearmanr(dd["x"], dd["y"])
    return {"x": x_nama, "y": y_nama, "lag_bulan": lag, "n": len(dd), "rho": round(r, 3), "p": p}


def bagian_korelasi(tag="", top=10):
    print("--- B. Korelasi Spearman (x mendahului y sebanyak 'lag' bulan) ---")
    baris = []
    for x in IKLIM:
        for L in LAG:
            r = korelasi(x, "titik_api", L)
            baris.append(r and {**r, "blok": "iklim->titik_api"})
    for x in IKLIM + ["titik_api"]:
        for y in TEKS:
            for L in LAG:
                r = korelasi(x, y, L)
                baris.append(r and {**r, "blok": "iklim/api->berita"})
    K = pd.DataFrame([b for b in baris if b])
    K["q_BH"] = bh(K["p"].values).round(4)
    K["p"] = K["p"].round(4)
    K.to_csv(f"hasil_korelasi{tag}.csv", index=False)
    print(f"{len(K)} uji dilakukan; q_BH < 0,05 pada {int((K['q_BH'] < 0.05).sum())} uji.")
    for blok, g in K.groupby("blok"):
        print(f"\n[{blok}] {top} korelasi terkuat:")
        print(g.reindex(g["rho"].abs().sort_values(ascending=False).index).head(top)
              [["x", "y", "lag_bulan", "n", "rho", "p", "q_BH"]].to_string(index=False))
    kunci = K[(K["x"] == "titik_api") & (K["y"].isin(["proporsi_relevan", "bahas_kemarau", "bahas_darurat"]))]
    if len(kunci):
        print("\n[Pasangan kunci: titik api -> volume/isi berita]")
        print(kunci[["x", "y", "lag_bulan", "n", "rho", "p", "q_BH"]].to_string(index=False))
    print()


def bagian_grafik():
    pilih = [("oni", "ONI"), ("hujan_mm", "Curah hujan (mm)"), ("titik_api", "Titik api (VIIRS)"),
             ("proporsi_relevan", "Proporsi berita relevan"), ("bahas_kemarau", "Membahas kemarau")]
    pilih = [(k, n) for k, n in pilih if k in RAW.columns]
    fig, ax = plt.subplots(len(pilih), 1, figsize=(10, 2 * len(pilih)), sharex=True)
    for a, (k, n) in zip(np.atleast_1d(ax), pilih):
        a.plot(RAW["bulan"], RAW[k], lw=1.4)
        a.set_ylabel(n, fontsize=7)
        a.tick_params(labelsize=7)
    np.atleast_1d(ax)[-1].set_xticks(range(0, len(RAW), 6))
    np.atleast_1d(ax)[-1].set_xticklabels(RAW["bulan"].iloc[::6], rotation=45, fontsize=7)
    plt.tight_layout()
    plt.savefig("grafik_deret.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    print("=" * 30, "1. DATA ASLI", "=" * 30)
    T = RAW.copy()
    bagian_fase()
    bagian_korelasi()
    bagian_grafik()

    print("=" * 30, "2. ANOMALI (musim dibuang)", "=" * 30)
    T = anomali(RAW)
    bagian_fase("_anomali")
    bagian_korelasi("_anomali", top=6)

    print("=" * 30, "3. TANPA TAHUN 2026", "=" * 30)
    T = RAW[RAW["bulan"] < "2026-01"].reset_index(drop=True)
    bagian_fase("_tanpa2026")
    bagian_korelasi("_tanpa2026", top=6)

    print("Tersimpan: hasil_fase*.csv, hasil_korelasi*.csv (tiga versi), grafik_deret.png")