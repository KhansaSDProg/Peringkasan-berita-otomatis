import numpy as np
import pandas as pd

BULAN_MULAI = "2021-01"
BULAN_PENUH_TERAKHIR = "2026-10"       # November 2026 baru berjalan sebagian
SEAS = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]
# Nama topik LDA (dari hasil 'python topik.py lda'). SESUAIKAN kalau urutan topikmu berbeda.
TOPIK_NAMA = {0: "kemarau", 1: "asap", 2: "campuran", 3: "pantau_hotspot",
              4: "hukum", 5: "pemadaman", 6: "pencegahan", 7: "gambut"}
KATA = {  # kata yang dihitung di teks berita relevan (teks sudah huruf kecil tanpa tanda baca)
    "bahas_kemarau": r"kemarau", "bahas_elnino": r"el ?nino", "bahas_darurat": r"darurat",
    "bahas_asap": r"asap", "bahas_hujan": r"hujan",
}


def baca_oni():
    o = pd.read_csv("oni.csv")
    o["SEAS"] = o["SEAS"].str.strip()
    # tiga bulan (mis. DJF) diberi label bulan tengahnya: DJF = Januari, ..., NDJ = Desember
    o["bulan"] = [f"{y}-{SEAS.index(s) + 1:02d}" for s, y in zip(o["SEAS"], o["YR"])]
    o = o.rename(columns={"ANOM": "oni"})[["bulan", "oni"]]
    o["fase"] = np.select([o["oni"] >= 0.5, o["oni"] <= -0.5], ["El Nino", "La Nina"], default="Netral")
    return o


def baca_firms():
    """Titik api per bulan: hanya VIIRS (MODIS dobel), keyakinan bukan rendah, tipe kebakaran vegetasi."""
    jumlah, frp = {}, {}
    pakai = ["acq_date", "instrument", "confidence", "frp", "type"]
    for ch in pd.read_csv("firms_raw.gnumeric", usecols=pakai, chunksize=1_000_000,
                          dtype={"instrument": str, "confidence": str}):
        ch = ch[(ch["instrument"] == "VIIRS") & (ch["confidence"] != "l") & (ch["type"].fillna(0) == 0)]
        ch = ch.assign(bulan=ch["acq_date"].str[:7])
        g = ch.groupby("bulan").agg(n=("frp", "size"), f=("frp", "sum"))
        for b, r in g.iterrows():
            jumlah[b] = jumlah.get(b, 0) + r["n"]
            frp[b] = frp.get(b, 0) + r["f"]
    return pd.DataFrame({"bulan": list(jumlah), "titik_api": list(jumlah.values()),
                         "frp_total": [round(v, 1) for v in frp.values()]})


def baca_cuaca():
    c = pd.read_csv("cuaca_bulanan.csv")
    c = c[c["n_hari"] >= 28]                          # buang bulan yang belum penuh
    g = c.groupby("bulan").agg(hujan_mm=("curah_hujan_mm", "mean"), rh_persen=("rh_persen", "mean"),
                               hari_kering=("hari_kering", "mean"), cdd_maks=("cdd_maks", "mean"))
    return g.round(2).reset_index()


def baca_teks():
    d = pd.read_csv("berita_bersih.csv", usecols=["bulan", "relevan", "isi_norm"])
    d = d[d["bulan"] >= BULAN_MULAI]
    a = d.groupby("bulan").agg(n_artikel=("relevan", "size"), n_relevan=("relevan", "sum"),
                               proporsi_relevan=("relevan", "mean")).reset_index()
    r = d[d["relevan"]].copy()
    for nama, pola in KATA.items():
        r[nama] = r["isi_norm"].str.contains(pola, regex=True)
    k = r.groupby("bulan")[list(KATA)].mean().reset_index()

    t = pd.read_csv("berita_topik.csv", usecols=["bulan", "topik"])
    t = t[t["bulan"] >= BULAN_MULAI]
    p = pd.crosstab(t["bulan"], t["topik"], normalize="index")
    p.columns = [f"proporsi_topik_{TOPIK_NAMA.get(int(c), c)}" for c in p.columns]
    return a.merge(k, on="bulan", how="left").merge(p.reset_index(), on="bulan", how="left")


def main():
    print("Membaca ONI...", flush=True)
    oni = baca_oni()
    print("Membaca FIRMS (lama)...", flush=True)
    api = baca_firms()
    print("Membaca cuaca dan teks...", flush=True)
    cuaca, teks = baca_cuaca(), baca_teks()

    semua = sorted(set(teks["bulan"]) | set(cuaca["bulan"]))
    T = pd.DataFrame({"bulan": [b for b in semua if BULAN_MULAI <= b]})
    for x in (oni, api, cuaca, teks):
        T = T.merge(x, on="bulan", how="left")
    # titik api bulan terakhir yang belum penuh tidak dipakai
    T.loc[T["bulan"] > BULAN_PENUH_TERAKHIR, ["titik_api", "frp_total"]] = np.nan
    T.round(4).to_csv("tabel_bulanan.csv", index=False)

    print(f"\nTersimpan: tabel_bulanan.csv ({len(T)} bulan, {T.shape[1]} kolom)")
    print("Bulan terisi per sumber:")
    for k in ("oni", "titik_api", "hujan_mm", "n_relevan"):
        print(f"  {k:10s}: {int(T[k].notna().sum())} bulan")
    print("\nBulan per fase ENSO:", T["fase"].value_counts().to_dict())
    print("\nContoh 5 baris terakhir (kolom utama):")
    print(T[["bulan", "oni", "fase", "titik_api", "hujan_mm", "rh_persen", "n_relevan",
             "proporsi_relevan"]].tail(5).to_string(index=False))


if __name__ == "__main__":
    main()