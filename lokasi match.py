import json
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from scipy.stats import spearmanr
from shapely.geometry import shape

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
SEED = 42
PROV = ["Riau", "Jambi", "Sumatera Selatan", "Kalimantan Barat", "Kalimantan Tengah",
        "Kalimantan Selatan", "Kalimantan Timur"]
ALIAS = {"south sumatra": "Sumatera Selatan", "west kalimantan": "Kalimantan Barat",
         "central kalimantan": "Kalimantan Tengah", "south kalimantan": "Kalimantan Selatan",
         "east kalimantan": "Kalimantan Timur", "sumatera selatan": "Sumatera Selatan"}
BULAN_PENUH_TERAKHIR = "2026-10"     # sama dengan gabung data.py
FILE_BATAS = "batas_provinsi.geojson"
LAT = (-5.5, 3.0)
LON = (99.0, 120.0)                  # kotak kasar untuk membuang titik di luar wilayah sebelum uji poligon


def bh(p):
    p = np.asarray(p, dtype=float)
    o = np.argsort(p)
    q = np.empty(len(p))
    m, pre = len(p), 1.0
    for r, i in zip(range(m, 0, -1), o[::-1]):
        pre = min(pre, p[i] * m / r)
        q[i] = pre
    return q


def triwulan(bulan):
    th, bl = bulan.split("-")
    return f"{th}-T{(int(bl) - 1) // 3 + 1}"


# ------------------------------------------------------------ 1. batas provinsi
def muat_batas(jalur):
    if jalur is None:
        if not os.path.exists(FILE_BATAS):
            import requests
            print("Mengunduh batas provinsi (geoBoundaries) ...")
            meta = requests.get("https://www.geoboundaries.org/api/current/gbOpen/IDN/ADM1/", timeout=60).json()
            url = meta.get("simplifiedGeometryGeoJSON") or meta["gjDownloadURL"]
            r = requests.get(url, timeout=300)
            r.raise_for_status()
            open(FILE_BATAS, "wb").write(r.content)
        jalur = FILE_BATAS
    gj = json.load(open(jalur, encoding="utf-8"))
    geom, nama = [], []
    for f in gj["features"]:
        p = f["properties"]
        n = str(p.get("shapeName") or p.get("NAME_1") or p.get("name") or "").strip()
        n = ALIAS.get(n.lower(), n)
        for k in PROV:
            if n.lower() == k.lower():
                geom.append(shape(f["geometry"]))
                nama.append(k)
    hilang = [k for k in PROV if k not in nama]
    print("Provinsi ditemukan di batas:", nama)
    if hilang:
        names = [str(f["properties"].get("shapeName")) for f in gj["features"]]
        sys.exit(f"Provinsi tidak ketemu di berkas batas: {hilang}\nNama yang ada: {names}\n"
                 "Tambahkan padanannya di ALIAS bagian atas skrip.")
    return geom, nama


# ------------------------------------------------------------ 2. titik api per provinsi
def titik_api_provinsi(geom, nama):
    pohon = shapely.STRtree(geom)
    nama = np.array(nama)
    jumlah = {}
    pakai = ["latitude", "longitude", "acq_date", "instrument", "confidence", "type"]
    total = 0
    for ch in pd.read_csv("firms_raw.gnumeric", usecols=pakai, chunksize=500_000,
                          dtype={"instrument": str, "confidence": str}):
        ch = ch[(ch["instrument"] == "VIIRS") & (ch["confidence"] != "l") & (ch["type"].fillna(0) == 0)]
        ch = ch[ch["latitude"].between(*LAT) & ch["longitude"].between(*LON)]
        if ch.empty:
            continue
        pts = shapely.points(ch["longitude"].values, ch["latitude"].values)
        i_pt, i_poly = pohon.query(pts, predicate="within")
        b = ch["acq_date"].str[:7].values[i_pt]
        for bl, pv in zip(b, nama[i_poly]):
            jumlah[(bl, pv)] = jumlah.get((bl, pv), 0) + 1
        total += len(i_pt)
    T = pd.DataFrame([(b, p, n) for (b, p), n in jumlah.items()], columns=["bulan", "provinsi", "titik_api"])
    T = T.sort_values(["bulan", "provinsi"])
    T.to_csv("titik_api_provinsi.csv", index=False)
    print(f"Titik api VIIRS di 7 provinsi: {total:,} (tersimpan titik_api_provinsi.csv)")
    return T


# ------------------------------------------------------------ 3. panel provinsi x triwulan
def susun_panel(T):
    b = pd.read_csv("berita_olah.csv")
    relevan = len(b)
    punya = b["provinsi"].isin(PROV)
    print(f"Berita relevan: {relevan}; menyebut salah satu dari 7 provinsi: {int(punya.sum())} "
          f"({100 * punya.mean():.0f}%); menyebut provinsi lain/kosong: {int((~punya).sum())}")
    nb = b[punya].groupby(["bulan", "provinsi"]).size().rename("berita").reset_index()
    c = pd.read_csv("cuaca_bulanan.csv")
    c = c[c["n_hari"] >= 28][["bulan", "provinsi", "curah_hujan_mm", "rh_persen"]]
    bulan = sorted(c["bulan"].unique())
    bulan = [x for x in bulan if x <= BULAN_PENUH_TERAKHIR]
    kisi = pd.MultiIndex.from_product([bulan, PROV], names=["bulan", "provinsi"]).to_frame(index=False)
    P = (kisi.merge(T, how="left").merge(nb, how="left").merge(c, how="left"))
    P[["titik_api", "berita"]] = P[["titik_api", "berita"]].fillna(0)
    P["triwulan"] = P["bulan"].map(triwulan)
    n_bulan = P.groupby("triwulan")["bulan"].nunique()
    penuh = n_bulan[n_bulan == 3].index
    P = P[P["triwulan"].isin(penuh)]
    Q = P.groupby(["triwulan", "provinsi"]).agg(titik_api=("titik_api", "sum"), berita=("berita", "sum"),
                                                hujan_mm=("curah_hujan_mm", "sum"),
                                                rh_persen=("rh_persen", "mean")).reset_index()
    for k in ("titik_api", "berita"):
        tot = Q.groupby("triwulan")[k].transform("sum")
        Q[f"porsi_{k}"] = np.where(tot > 0, Q[k] / tot.replace(0, np.nan), np.nan)
    Q.round(4).to_csv("hasil_lokasi_triwulan.csv", index=False)
    print(f"Panel: {Q['triwulan'].nunique()} triwulan penuh x {len(PROV)} provinsi = {len(Q)} baris")
    return Q


# ------------------------------------------------------------ 4. uji
def korel(x, y, min_n=8):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_n or np.nanstd(x[ok]) == 0 or np.nanstd(y[ok]) == 0:
        return np.nan, np.nan, int(ok.sum())
    r, p = spearmanr(x[ok], y[ok])
    return r, p, int(ok.sum())


def uji(Q):
    hasil = []
    print("\n--- (a) Seluruh provinsi x triwulan (porsi dipakai supaya naik-turunnya volume berita umum tidak ikut) ---")
    for nm, x, y in [("porsi berita ~ porsi titik api", "porsi_berita", "porsi_titik_api"),
                     ("jumlah berita ~ jumlah titik api", "berita", "titik_api"),
                     ("porsi berita ~ hujan", "porsi_berita", "hujan_mm"),
                     ("porsi berita ~ kelembapan", "porsi_berita", "rh_persen")]:
        r, p, n = korel(Q[x].values, Q[y].values)
        hasil.append({"uji": "(a) gabungan", "rincian": nm, "n": n, "rho": r, "p": p})
        print(f"  {nm:36s} n={n:3d}  rho={r:6.3f}  p={p:.4f}")

    print("\n--- (b) Per provinsi: berita ~ titik api antar triwulan ---")
    sub = []
    for pv in PROV:
        g = Q[Q["provinsi"] == pv]
        r, p, n = korel(g["berita"].values.astype(float), g["titik_api"].values.astype(float))
        sub.append({"uji": "(b) per provinsi", "rincian": pv, "n": n, "rho": r, "p": p})
    S = pd.DataFrame(sub)
    S["q_BH"] = np.where(S["p"].notna(), bh(S["p"].fillna(1).values), np.nan)
    for _, r in S.iterrows():
        print(f"  {r['rincian']:20s} n={int(r['n']):3d}  rho={r['rho']:6.3f}  p={r['p']:.4f}  q={r['q_BH']:.4f}")
    hasil += S.to_dict("records")

    print("\n--- (c) Per triwulan: apakah provinsi yang paling banyak diberitakan = yang titik apinya terbanyak? ---")
    rng = np.random.default_rng(SEED)
    rho_q, top1, top3, ada = [], 0, [], 0
    acak1, acak3 = [], []
    for tw, g in Q.groupby("triwulan"):
        a, b = g["berita"].values.astype(float), g["titik_api"].values.astype(float)
        if a.sum() == 0 or b.sum() == 0:
            continue
        ada += 1
        r, _, _ = korel(a, b, min_n=5)      # hanya 7 provinsi per triwulan
        rho_q.append(r)
        top1 += int(np.argmax(a) == np.argmax(b))
        top3.append(len(set(np.argsort(-a)[:3]) & set(np.argsort(-b)[:3])))
        acak1.append(1 / len(a))
        # harapan kebetulan untuk top-3: 3*3/7
        acak3.append(9 / len(a))
    perm1, perm3 = [], []
    for _ in range(2000):
        s1, s3 = 0, 0
        for tw, g in Q.groupby("triwulan"):
            a, b = g["berita"].values.astype(float), g["titik_api"].values.astype(float)
            if a.sum() == 0 or b.sum() == 0:
                continue
            bp = rng.permutation(b)
            s1 += int(np.argmax(a) == np.argmax(bp))
            s3 += len(set(np.argsort(-a)[:3]) & set(np.argsort(-bp)[:3]))
        perm1.append(s1)
        perm3.append(s3)
    p1 = (1 + np.sum(np.array(perm1) >= top1)) / (1 + len(perm1))
    p3 = (1 + np.sum(np.array(perm3) >= sum(top3))) / (1 + len(perm3))
    rho_med = float(np.nanmedian(rho_q)) if rho_q else np.nan
    print(f"  Triwulan yang bisa dinilai: {ada}")
    print(f"  Korelasi peringkat 7 provinsi, median antar triwulan: rho = {rho_med:.3f}")
    print(f"  Provinsi teratas SAMA: {top1} dari {ada} triwulan ({100 * top1 / max(ada, 1):.0f}%); kebetulan ~ {100 / len(PROV):.0f}%; p = {p1:.4f}")
    print(f"  Rata-rata irisan 3 teratas: {np.mean(top3):.2f} dari 3; kebetulan ~ {9 / len(PROV):.2f}; p = {p3:.4f}")
    hasil += [{"uji": "(c) per triwulan", "rincian": "rho peringkat (median)", "n": ada, "rho": rho_med},
              {"uji": "(c) per triwulan", "rincian": "provinsi teratas sama", "n": ada, "rho": top1 / max(ada, 1), "p": p1},
              {"uji": "(c) per triwulan", "rincian": "irisan 3 teratas (rata2)", "n": ada, "rho": float(np.mean(top3)), "p": p3}]
    H = pd.DataFrame(hasil)
    H[[c for c in ("rho", "p", "q_BH") if c in H]] = H[[c for c in ("rho", "p", "q_BH") if c in H]].round(4)
    H.to_csv("hasil_lokasi_uji.csv", index=False)
    print("\n  (n kecil: ~23 triwulan per provinsi. Baca sebagai arah.)")


def grafik(Q):
    tw = sorted(Q["triwulan"].unique())
    M1 = Q.pivot(index="provinsi", columns="triwulan", values="porsi_berita").reindex(PROV)[tw]
    M2 = Q.pivot(index="provinsi", columns="triwulan", values="porsi_titik_api").reindex(PROV)[tw]
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for a, M, jd in zip(ax, (M1, M2), ("Porsi berita per provinsi", "Porsi titik api per provinsi")):
        a.imshow(M.values.astype(float), aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
        a.set_yticks(range(len(PROV)))
        a.set_yticklabels(PROV, fontsize=7)
        a.set_title(jd, fontsize=9)
    ax[1].set_xticks(range(len(tw)))
    ax[1].set_xticklabels(tw, rotation=70, fontsize=6)
    plt.tight_layout()
    plt.savefig("grafik_lokasi.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    jalur = sys.argv[1] if len(sys.argv) > 1 else None
    geom, nama = muat_batas(jalur)
    T = titik_api_provinsi(geom, nama)
    Q = susun_panel(T)
    uji(Q)
    grafik(Q)
    print("\nTersimpan: titik_api_provinsi.csv, hasil_lokasi_triwulan.csv, hasil_lokasi_uji.csv, grafik_lokasi.png")