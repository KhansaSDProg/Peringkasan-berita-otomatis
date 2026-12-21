import re
import sys
import warnings

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from scipy.stats import wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")
FILE_MASUK = "berita_olah.csv"
BULAN_MULAI = "2021-01"
MAKS_ARTIKEL = 30          # per bulan; diacak supaya bulan yang menumpuk (mis. 2026-08) setara
JUMLAH_KALIMAT = 5
MIN_KATA, MAKS_KATA = 8, 60
AMBANG_KEMBAR = 0.6        # kalimat yang terlalu mirip dengan yang sudah terpilih dilewati
SAMPEL_BULAN = 12
SEED = 42
STOP = set(StopWordRemoverFactory().get_stop_words())
SERING = {"karhutla", "kebakaran", "hutan", "lahan", "api", "titik"}   # ada di hampir semua berita
POLA_TOPIK = re.compile(
    r"\b(karhutla|kebakaran|api|titik|asap|lahan|hutan|hotspot|gambut|kemarau|bmkg|hujan|"
    r"el nino|darurat|bencana)\b", flags=re.IGNORECASE)
POLA_LUAS = re.compile(r"\d[\d.,]*\s*(?:juta|ribu)?\s*(?:hektare|hektar|ha)\b", flags=re.IGNORECASE)
PROVINSI = ["Riau", "Jambi", "Sumatera Selatan", "Sumatera Utara", "Sumatera Barat", "Aceh",
            "Kalimantan Barat", "Kalimantan Tengah", "Kalimantan Selatan", "Kalimantan Timur",
            "Kalimantan Utara", "Sulawesi", "Papua", "Jawa Timur", "Nusa Tenggara"]


def kata(k):
    return [w for w in re.findall(r"[a-z]+", k.lower()) if w not in STOP and len(w) > 2]


def buang_judul(kal, judul):
    if not kal:
        return kal
    a, b = set(kata(kal[0])), set(kata(judul))
    return kal[1:] if a and b and len(a & b) / len(a | b) > 0.6 else kal


# ------------------------------------------------------------ kalimat kandidat
def kumpulkan(d):
    baris = []
    for bln, g in d.groupby("bulan"):
        g = g.sample(min(MAKS_ARTIKEL, len(g)), random_state=SEED)
        for aid, r in g.iterrows():
            for k in buang_judul(r["kalimat"].split("|||"), r["judul"]):
                n = len(k.split())
                if MIN_KATA <= n <= MAKS_KATA and POLA_TOPIK.search(k):
                    baris.append({"bulan": bln, "aid": aid, "kalimat": k, "provinsi": r["provinsi"]})
    return pd.DataFrame(baris)


# ------------------------------------------------------------ representasi
def rep_tfidf(kal_semua):
    v = TfidfVectorizer(tokenizer=kata, lowercase=False, token_pattern=None, sublinear_tf=True)
    X = v.fit_transform(kal_semua)
    return X, v


def rep_w2v(kal_semua, v_tfidf):
    token = [kata(k) for k in kal_semua]
    m = Word2Vec(token, vector_size=100, window=5, min_count=3, sg=1, epochs=20,
                 workers=1, seed=SEED)
    idf = dict(zip(v_tfidf.get_feature_names_out(), v_tfidf.idf_))
    V = np.zeros((len(token), 100))
    for i, t in enumerate(token):
        w = [(m.wv[x], idf.get(x, 1.0)) for x in t if x in m.wv]
        if w:
            V[i] = sum(vec * bobot for vec, bobot in w) / sum(b for _, b in w)
    return V


def rep_sbert(kal_semua):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    return model.encode(kal_semua, batch_size=64, show_progress_bar=True)


# ------------------------------------------------------------ pemeringkat
def pagerank(M, d=0.85, iterasi=100):
    n = M.shape[0]
    j = M.sum(axis=1, keepdims=True)
    j[j == 0] = 1
    P = M / j
    r = np.full(n, 1 / n)
    for _ in range(iterasi):
        baru = (1 - d) / n + d * P.T @ r
        if np.abs(baru - r).sum() < 1e-6:
            return baru
        r = baru
    return r


def sim(V):
    S = np.clip(cosine_similarity(V), 0, None)
    np.fill_diagonal(S, 0)
    return S


def skor_textrank(V):
    return pagerank(sim(V))


def skor_lexrank(V):
    S = sim(V)
    n = S.shape[0]
    ambang = np.percentile(S[np.triu_indices(n, 1)], 90)   # hubungkan 10% pasangan termirip
    return pagerank((S > ambang).astype(float))


def skor_centroid(V):
    pusat = np.asarray(V.mean(axis=0)).reshape(1, -1)
    return cosine_similarity(V, pusat).ravel()


PERINGKAT = {"textrank": skor_textrank, "lexrank": skor_lexrank, "centroid": skor_centroid}


def pilih(skor, S_netral, n=JUMLAH_KALIMAT):
    """Ambil kalimat berskor tertinggi yang tidak kembar dengan yang sudah terpilih."""
    terpilih = []
    for i in np.argsort(skor)[::-1]:
        if all(S_netral[i, j] < AMBANG_KEMBAR for j in terpilih):
            terpilih.append(i)
        if len(terpilih) == n:
            break
    return sorted(terpilih)


# ------------------------------------------------------------ metrik
def metrik(ringkas_kal, g_bulan_artikel, kal_bulan):
    teks = " ".join(ringkas_kal).lower()
    # (1) provinsi yang diberitakan >= 2 artikel bulan itu: berapa yang tersebut di ringkasan
    cnt = g_bulan_artikel["provinsi"].dropna().value_counts()
    penting = [p for p, c in cnt.items() if c >= 2]
    cak_prov = np.mean([p.lower() in teks for p in penting]) if penting else np.nan
    # (2) 20 kata (selain kata sangat umum) yang tersebar di paling banyak artikel
    df = {}
    for _, g in kal_bulan.groupby("aid"):
        for w in set(sum((kata(k) for k in g["kalimat"]), [])):
            df[w] = df.get(w, 0) + 1
    top = [w for w, _ in sorted(df.items(), key=lambda x: -x[1]) if w not in SERING][:20]
    tok = set(kata(teks))
    cak_kata = np.mean([w in tok for w in top]) if top else np.nan
    # (3) kepadatan fakta: porsi kalimat ringkasan yang memuat luas (hektare) atau nama provinsi
    fakta = np.mean([bool(POLA_LUAS.search(k)) or any(p.lower() in k.lower() for p in PROVINSI)
                     for k in ringkas_kal])
    return cak_prov, cak_kata, fakta


def uji_beda(N):
    """Uji berpasangan Wilcoxon antar sistem (satu pasangan nilai per bulan)."""
    pasangan = [("textrank_tfidf", "textrank_w2v", "representasi"),
                ("textrank_tfidf", "lexrank_tfidf", "metode"),
                ("textrank_tfidf", "centroid_tfidf", "metode"),
                ("textrank_tfidf", "acak", "pembanding")]
    print("\nUji berpasangan Wilcoxon per bulan (p < 0,05 = beda nyata; selisih = sistem 1 dikurangi sistem 2):")
    for a, b, ket in pasangan:
        for met in ("cakupan_kata", "cakupan_provinsi", "kepadatan_fakta"):
            P = N.pivot(index="bulan", columns="sistem", values=met)[[a, b]].dropna()
            if len(P) >= 10 and (P[a] - P[b]).abs().sum() > 0:
                p = wilcoxon(P[a], P[b]).pvalue
                print(f"  {ket:12s} {a} vs {b} | {met:16s}: selisih {P[a].mean() - P[b].mean():+.3f}, p = {p:.4f}")


def main():
    args = sys.argv[1:]
    pakai_sbert = "--sbert" in args
    angka = [a for a in args if a.isdigit()]
    uji = int(angka[0]) if angka else None

    d = pd.read_csv(FILE_MASUK)
    d = d[d["bulan"] >= BULAN_MULAI]
    c = kumpulkan(d)
    bulan_list = sorted(c["bulan"].unique())
    print(f"Kalimat kandidat: {len(c)} dari {len(bulan_list)} bulan", flush=True)

    kal_semua = c["kalimat"].tolist()
    X, v = rep_tfidf(kal_semua)
    REP = {"tfidf": X}
    print("Melatih Word2Vec...", flush=True)
    REP["w2v"] = rep_w2v(kal_semua, v)
    if pakai_sbert:
        print("Menghitung embedding SBERT (lama)...", flush=True)
        REP["sbert"] = rep_sbert(kal_semua)

    if uji:
        bulan_list = bulan_list[:uji]
    hasil, nilai = [], []
    for bln in bulan_list:
        idx = np.where(c["bulan"].values == bln)[0]
        if len(idx) < JUMLAH_KALIMAT * 2:
            continue
        kb = c.iloc[idx]
        S_netral = sim(X[idx])                         # ruang TF-IDF untuk menyaring kalimat kembar
        arts = d[d.index.isin(kb["aid"].unique())]
        rng = np.random.default_rng(SEED)
        sistem = {"acak": rng.random(len(idx))}
        for nr, V in REP.items():
            Vb = V[idx]
            for nm, f in PERINGKAT.items():
                sistem[f"{nm}_{nr}"] = f(Vb)
        for nama, skor in sistem.items():
            pil = pilih(skor, S_netral)
            kal_pil = kb["kalimat"].iloc[pil].tolist()
            hasil.append({"bulan": bln, "n_artikel": kb["aid"].nunique(), "sistem": nama,
                          "ringkasan": " ".join(kal_pil)})
            cp, ck, ff = metrik(kal_pil, arts, kb)
            nilai.append({"bulan": bln, "sistem": nama, "cakupan_provinsi": cp,
                          "cakupan_kata": ck, "kepadatan_fakta": ff})

    H = pd.DataFrame(hasil)
    N = pd.DataFrame(nilai)
    if uji:
        for bln in bulan_list:
            print("=" * 70, "\n", bln)
            for s in ("acak", "textrank_tfidf", "textrank_w2v"):
                t = H[(H.bulan == bln) & (H.sistem == s)]["ringkasan"]
                if len(t):
                    print(f"[{s}]", t.iloc[0][:400])
        print("\n", N.groupby("sistem")[["cakupan_provinsi", "cakupan_kata", "kepadatan_fakta"]].mean().round(3))
        return

    H.to_csv("ringkasan_bulanan.csv", index=False, encoding="utf-8")
    M = N.groupby("sistem")[["cakupan_provinsi", "cakupan_kata", "kepadatan_fakta"]].mean().round(3)
    M["n_bulan"] = N.groupby("sistem").size()
    M.sort_values("cakupan_kata", ascending=False).to_csv("metrik_sistem.csv", encoding="utf-8")
    print("\nPerbandingan sistem (rata-rata seluruh bulan, makin besar makin baik):")
    print(M.sort_values("cakupan_kata", ascending=False).to_string())

    N.to_csv("metrik_bulanan.csv", index=False, encoding="utf-8")
    uji_beda(N)

    # sampel manual: 12 bulan, 4 sistem, urutan diacak (penilaian buta)
    pilihan = ["acak", "textrank_tfidf", "textrank_w2v"] + (["textrank_sbert"] if pakai_sbert else ["lexrank_tfidf"])
    rng = np.random.default_rng(SEED)
    bulan_sampel = sorted(rng.choice(sorted(H["bulan"].unique()), min(SAMPEL_BULAN, H["bulan"].nunique()),
                                     replace=False))
    baris, kunci = [], []
    for i, bln in enumerate(bulan_sampel, 1):
        urut = list(rng.permutation(pilihan))
        row = {"no": i, "bulan": bln}
        for huruf, s in zip("ABCD", urut):
            row[f"ringkasan_{huruf}"] = H[(H.bulan == bln) & (H.sistem == s)]["ringkasan"].iloc[0]
            for aspek in ("informatif", "koheren", "fakta"):
                row[f"{aspek}_{huruf}"] = ""
            kunci.append({"no": i, "huruf": huruf, "sistem": s})
        baris.append(row)
    pd.DataFrame(baris).to_csv("sampel_manual_bulanan.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(kunci).to_csv("kunci_manual_bulanan.csv", index=False)
    print("\nTersimpan: ringkasan_bulanan.csv, metrik_sistem.csv, sampel_manual_bulanan.csv, kunci_manual_bulanan.csv")


if __name__ == "__main__":
    main()