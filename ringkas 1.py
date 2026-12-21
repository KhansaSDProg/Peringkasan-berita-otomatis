import re
import sys

import numpy as np
import pandas as pd
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FILE_MASUK = "berita_olah.csv"
JUMLAH_KALIMAT = 3          # panjang ringkasan
MIN_KALIMAT = 5             # artikel lebih pendek tidak diringkas
SAMPEL_MANUAL = 40
SEED = 42
AMBANG_LEXRANK = 0.1
STOP = set(StopWordRemoverFactory().get_stop_words())


# ----------------------------------------------------------- persiapan kalimat
def kata_kalimat(k):
    return [w for w in re.findall(r"[a-z]+", k.lower()) if w not in STOP and len(w) > 2]


def buang_judul(kal, judul):
    """Kalimat pertama sering hanya mengulang judul; buang supaya ringkasan tidak mubazir."""
    if not kal:
        return kal
    a, b = set(kata_kalimat(kal[0])), set(kata_kalimat(judul))
    if a and b and len(a & b) / len(a | b) > 0.6:
        return kal[1:]
    return kal


def matriks_mirip(kal):
    """Kalimat -> TF-IDF -> cosine similarity antar kalimat."""
    v = TfidfVectorizer(tokenizer=kata_kalimat, lowercase=False, sublinear_tf=True, token_pattern=None)
    try:
        X = v.fit_transform(kal)
    except ValueError:                     # semua kata terbuang
        return np.zeros((len(kal), len(kal)))
    S = cosine_similarity(X)
    np.fill_diagonal(S, 0)
    return S


def pagerank(M, d=0.85, iterasi=100, tol=1e-6):
    """PageRank sederhana: skor kalimat tinggi kalau mirip dengan banyak kalimat penting."""
    n = M.shape[0]
    jumlah = M.sum(axis=1, keepdims=True)
    jumlah[jumlah == 0] = 1
    P = M / jumlah
    r = np.full(n, 1 / n)
    for _ in range(iterasi):
        baru = (1 - d) / n + d * P.T @ r
        if np.abs(baru - r).sum() < tol:
            break
        r = baru
    return r


def pilih(skor, kal, n=JUMLAH_KALIMAT):
    """Ambil n kalimat berskor tertinggi, lalu urutkan sesuai posisi asli di artikel."""
    idx = sorted(np.argsort(skor)[::-1][:n])
    return " ".join(kal[i] for i in idx)


# ----------------------------------------------------------- tiga metode
def lead3(kal):
    return " ".join(kal[:JUMLAH_KALIMAT])


def textrank(kal):
    return pilih(pagerank(matriks_mirip(kal)), kal)


def lexrank(kal):
    S = matriks_mirip(kal)
    G = (S > AMBANG_LEXRANK).astype(float)       # graf: hanya kalimat yang cukup mirip yang terhubung
    return pilih(pagerank(G), kal)


METODE = {"lead3": lead3, "textrank": textrank, "lexrank": lexrank}


# ----------------------------------------------------------- uji fakta (regex)
POLA_LUAS = re.compile(
    r"(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?)\s*(?:juta|ribu)?\s*(?:hektare|hektar|ha)\b",
    flags=re.IGNORECASE)


def angka_luas(teks):
    return {a for a in POLA_LUAS.findall(teks)}


def uji_fakta(d, kolom):
    """Seberapa banyak fakta penting dari artikel yang masih ada di ringkasan?"""
    ada_luas = d["n_luas"] > 0
    luas = [bool(angka_luas(a) & angka_luas(r)) for a, r in zip(d["kalimat"], d[kolom])]
    luas_ok = pd.Series(luas, index=d.index)[ada_luas].mean()
    ada_prov = d["provinsi"].notna()
    prov = [str(p).lower() in r.lower() for p, r in zip(d["provinsi"], d[kolom])]
    prov_ok = pd.Series(prov, index=d.index)[ada_prov].mean()
    return round(luas_ok, 3), round(prov_ok, 3)


def main():
    d = pd.read_csv(FILE_MASUK)
    d = d[d["n_kalimat"] >= MIN_KALIMAT].reset_index(drop=True)
    uji = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if uji:
        d = d.head(uji)
    print(f"Meringkas {len(d)} artikel (3 metode)...", flush=True)

    daftar = [buang_judul(k.split("|||"), j) for k, j in zip(d["kalimat"], d["judul"])]
    for nama, fungsi in METODE.items():
        d[nama] = [fungsi(kal) if len(kal) >= JUMLAH_KALIMAT else " ".join(kal) for kal in daftar]
    d["n_kata_asli"] = d["kalimat"].map(lambda t: len(t.replace("|||", " ").split()))

    if uji:
        for _, r in d.iterrows():
            print("=" * 70)
            print(r["judul"][:90])
            for m in METODE:
                print(f"[{m}]", r[m][:350])
        return

    kol = ["bulan", "tanggal", "sumber", "judul", "provinsi", "luas_ha_maks", "n_kalimat",
           "n_kata_asli", "lead3", "textrank", "lexrank"]
    d[kol].to_csv("ringkasan.csv", index=False, encoding="utf-8")
    print("Tersimpan: ringkasan.csv")

    print("\nPanjang ringkasan (kata, rata-rata) dan kompresi:")
    for m in METODE:
        n = d[m].map(lambda t: len(t.split())).mean()
        print(f"  {m:9s}: {n:5.0f} kata  ({n / d['n_kata_asli'].mean():.1%} dari artikel)")

    print("\nUji fakta regex (kelengkapan): luas lahan terbawa | provinsi terbawa")
    for m in METODE:
        lu, pr = uji_fakta(d, m)
        print(f"  {m:9s}: {lu:.1%} | {pr:.1%}")

    # sampel untuk penilaian manual: acak, urutan metode diacak per artikel (penilaian buta)
    rng = np.random.default_rng(SEED)
    sampel = d.sample(min(SAMPEL_MANUAL, len(d)), random_state=SEED).reset_index(drop=True)
    baris, kunci = [], []
    for i, r in sampel.iterrows():
        urut = list(rng.permutation(list(METODE)))
        row = {"no": i + 1, "judul": r["judul"], "artikel": r["kalimat"].replace("|||", " ")[:3000]}
        for huruf, m in zip("ABC", urut):
            row[f"ringkasan_{huruf}"] = r[m]
            for aspek in ("informatif", "koheren", "fakta"):
                row[f"{aspek}_{huruf}"] = ""        # diisi penilai, skala 1-5
            kunci.append({"no": i + 1, "huruf": huruf, "metode": m})
        baris.append(row)
    pd.DataFrame(baris).to_csv("sampel_manual.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(kunci).to_csv("kunci_sampel.csv", index=False)
    print(f"\nTersimpan: sampel_manual.csv ({len(baris)} artikel untuk penilai) dan kunci_sampel.csv")


if __name__ == "__main__":
    main()