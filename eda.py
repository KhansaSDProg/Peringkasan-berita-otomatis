import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from wordcloud import WordCloud
except ImportError:
    WordCloud = None

FOLDER = "gambar_eda"
WARNA = "#4C78A8"
os.makedirs(FOLDER, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def simpan(nama):
    plt.tight_layout()
    plt.savefig(os.path.join(FOLDER, nama), dpi=150)
    plt.close()
    print("  tersimpan:", nama)


def awan(frekuensi, nama, judul):
    if WordCloud is None:
        print("  (wordcloud belum terpasang, dilewati:", nama, ")")
        return
    w = WordCloud(width=1000, height=500, background_color="white", colormap="viridis",
                  max_words=100, random_state=1).generate_from_frequencies(frekuensi)
    plt.figure(figsize=(10, 5))
    plt.imshow(w, interpolation="bilinear")
    plt.axis("off")
    plt.title(judul)
    simpan(nama)


def main():
    d = pd.read_csv("berita_olah.csv")
    d["tahun"] = d["bulan"].str[:4]
    kata = d["isi_olah"].fillna("").str.split()
    print(f"Artikel: {len(d)} | total kata (setelah stem): {int(kata.map(len).sum())}\n")

    # 1. Panjang artikel
    print("1. Histogram panjang artikel")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].hist(d["n_kata"].clip(upper=d["n_kata"].quantile(0.99)), bins=40, color=WARNA)
    ax[0].axvline(d["n_kata"].median(), color="k", ls="--", lw=1)
    ax[0].set_title(f"Kata per artikel (median {int(d['n_kata'].median())})")
    ax[0].set_xlabel("jumlah kata"); ax[0].set_ylabel("jumlah artikel")
    ax[1].hist(d["n_kalimat"].clip(upper=d["n_kalimat"].quantile(0.99)), bins=40, color="#F58518")
    ax[1].axvline(d["n_kalimat"].median(), color="k", ls="--", lw=1)
    ax[1].set_title(f"Kalimat per artikel (median {int(d['n_kalimat'].median())})")
    ax[1].set_xlabel("jumlah kalimat")
    simpan("01_panjang_artikel.png")

    # 2. Panjang kata (huruf per kata)
    print("2. Histogram panjang kata")
    panjang = Counter(len(k) for isi in kata for k in isi)
    xs = sorted(x for x in panjang if x <= 15)
    plt.figure(figsize=(6, 3.5))
    plt.bar(xs, [panjang[x] for x in xs], color=WARNA)
    rata = sum(k * v for k, v in panjang.items()) / sum(panjang.values())
    plt.title(f"Panjang kata (rata-rata {rata:.1f} huruf)")
    plt.xlabel("jumlah huruf"); plt.ylabel("frekuensi")
    simpan("02_panjang_kata.png")

    # 3. Frekuensi kata dan Zipf
    print("3. Kata teratas, bigram, dan hukum Zipf")
    frek = Counter(k for isi in kata for k in isi)
    top = frek.most_common(20)
    plt.figure(figsize=(7, 5))
    plt.barh([k for k, _ in top][::-1], [v for _, v in top][::-1], color=WARNA)
    plt.title("20 kata paling sering (setelah stopword dan stemming)")
    simpan("03_kata_teratas.png")

    bigram = Counter()
    for isi in kata:
        bigram.update(zip(isi, isi[1:]))
    tb = bigram.most_common(15)
    plt.figure(figsize=(7, 4.5))
    plt.barh([" ".join(b) for b, _ in tb][::-1], [v for _, v in tb][::-1], color="#F58518")
    plt.title("15 pasangan kata paling sering")
    simpan("04_bigram.png")

    nilai = np.array(sorted(frek.values(), reverse=True))
    plt.figure(figsize=(5.5, 4))
    plt.loglog(np.arange(1, len(nilai) + 1), nilai, color=WARNA)
    plt.title("Hukum Zipf: peringkat kata lawan frekuensi")
    plt.xlabel("peringkat (log)"); plt.ylabel("frekuensi (log)")
    simpan("05_zipf.png")

    # 4. Word cloud keseluruhan
    print("4. Word cloud")
    awan(dict(frek), "06_wordcloud_semua.png", "Word cloud seluruh berita karhutla")

    # 5. Per fase ENSO
    if os.path.exists("tabel_bulanan.csv"):
        fase = pd.read_csv("tabel_bulanan.csv")[["bulan", "fase"]]
        d = d.merge(fase, on="bulan", how="left")
        kata = d["isi_olah"].fillna("").str.split()
        fr = {f: Counter(k for isi in kata[d["fase"] == f] for k in isi) for f in ("El Nino", "La Nina")}
        n = {f: sum(c.values()) for f, c in fr.items()}
        print("5. Per fase ENSO. Jumlah artikel:", d["fase"].value_counts().to_dict())
        for f, c in fr.items():
            if c:
                awan(dict(c), f"07_wordcloud_{f.replace(' ', '').lower()}.png", f"Word cloud saat {f}")
        if all(n.values()):
            # kata khas dihitung dari JUMLAH ARTIKEL yang memuat kata itu (bukan jumlah kemunculan),
            # supaya satu artikel panjang yang mengulang sebuah nama tidak mendominasi
            na = {f: int((d["fase"] == f).sum()) for f in fr}
            dfc = {f: Counter(w for isi in kata[d["fase"] == f] for w in set(isi)) for f in fr}
            semua = set(dfc["El Nino"]) | set(dfc["La Nina"])
            skor = {k: np.log((dfc["El Nino"][k] + 1) / (na["El Nino"] + 2))
                       - np.log((dfc["La Nina"][k] + 1) / (na["La Nina"] + 2))
                    for k in semua if dfc["El Nino"][k] + dfc["La Nina"][k] >= 25}
            urut = sorted(skor, key=skor.get)
            khas_ln = [k for k in urut if skor[k] < 0][:12]            # lebih khas La Nina
            khas_en = [k for k in urut[::-1] if skor[k] > 0][:12]      # lebih khas El Nino
            plt.figure(figsize=(7, 5.5))
            kata_plot = khas_ln[::-1] + khas_en[::-1]
            plt.barh(kata_plot, [skor[k] for k in kata_plot],
                     color=["#E45756" if skor[k] > 0 else "#4C78A8" for k in kata_plot])
            plt.axvline(0, color="k", lw=0.8)
            plt.title("Kata khas: La Nina (kiri, biru) lawan El Nino (kanan, merah)")
            plt.xlabel("selisih log-frekuensi relatif")
            simpan("08_kata_khas_fase.png")
            print("   Kata khas El Nino:", ", ".join(khas_en))
            print("   Kata khas La Nina:", ", ".join(khas_ln))

    # 6. Sebaran artikel per bulan, sumber, provinsi, luas
    print("6. Sebaran data")
    per = d.groupby("bulan").size()
    plt.figure(figsize=(10, 3))
    plt.bar(range(len(per)), per.values, color=WARNA)
    plt.xticks(range(0, len(per), 6), per.index[::6], rotation=45, fontsize=7)
    plt.title("Jumlah artikel relevan per bulan")
    simpan("09_artikel_per_bulan.png")

    s = d["sumber"].value_counts().head(15)
    plt.figure(figsize=(7, 4.5))
    plt.barh(s.index[::-1], s.values[::-1], color=WARNA)
    plt.title("15 sumber berita terbanyak")
    simpan("10_sumber.png")

    p = d["provinsi"].dropna().value_counts().head(12)
    plt.figure(figsize=(7, 4))
    plt.barh(p.index[::-1], p.values[::-1], color="#F58518")
    plt.title("Provinsi yang paling sering diberitakan")
    simpan("11_provinsi.png")

    luas = d["luas_ha_maks"].dropna()
    luas = luas[luas > 0]
    n_besar = int((luas > 2_000_000).sum())
    luas = luas[luas <= 2_000_000]          # di atas 2 juta ha = luas nasional/hutan, bukan satu kebakaran
    print(f"   luas > 2 juta ha dibuang dari grafik: {n_besar} artikel")
    if len(luas):
        plt.figure(figsize=(6, 3.5))
        plt.hist(np.log10(luas), bins=30, color=WARNA)
        plt.title(f"Luas lahan yang disebut (n={len(luas)})")
        plt.xlabel("log10(hektare): 2 = 100 ha, 4 = 10.000 ha"); plt.ylabel("jumlah artikel")
        simpan("12_luas_lahan.png")
        print(f"   luas: median {luas.median():,.0f} ha | maks {luas.max():,.0f} ha")

    print(f"\nSelesai. Semua gambar ada di folder {FOLDER}/")


if __name__ == "__main__":
    main()