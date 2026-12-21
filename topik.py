import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

warnings.filterwarnings("ignore")
FILE_MASUK = "berita_olah.csv"
RANGE_K = range(4, 11)
RANGE_TOPIK = (5, 6, 7, 8)
SEED = 42


def muat():
    d = pd.read_csv(FILE_MASUK)
    d = d[d["n_kata"] >= 30].reset_index(drop=True)
    d["tahun"] = d["bulan"].str[:4]
    d["id"] = d.index
    return d


def buat_tfidf(d):
    # max_df=0.5: kata di >50% artikel dibuang; min_df=5: kata di <5 artikel dibuang
    tfidf = TfidfVectorizer(max_df=0.5, min_df=5, ngram_range=(1, 2), sublinear_tf=True)
    X = tfidf.fit_transform(d["isi_olah"])
    return X, np.array(tfidf.get_feature_names_out())


def bagian_tfidf(d):
    X, istilah = buat_tfidf(d)
    print(f"Matriks TF-IDF: {X.shape[0]} artikel x {X.shape[1]} istilah")
    S = cosine_similarity(X)
    np.fill_diagonal(S, 0)
    n_mirip = int((S.max(axis=1) > 0.9).sum())
    print(f"Artikel hampir kembar (similarity > 0.9): {n_mirip}")
    i = int(np.argmax(S.max(axis=1)))
    j = int(S[i].argmax())
    print("Pasangan paling mirip:", round(S[i, j], 3))
    print("  -", d.loc[i, "judul"][:80])
    print("  -", d.loc[j, "judul"][:80])
    rata = np.asarray(X.mean(axis=0)).ravel()
    print("\n15 istilah berbobot TF-IDF tertinggi:")
    print(", ".join(istilah[np.argsort(rata)[::-1][:15]]))


def bagian_klaster(d):
    X, istilah = buat_tfidf(d)
    Z = normalize(TruncatedSVD(n_components=100, random_state=SEED).fit_transform(X))
    skor = {}
    for k in RANGE_K:
        label = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(Z)
        skor[k] = silhouette_score(Z, label)
    print("Silhouette per jumlah klaster:", {k: round(v, 3) for k, v in skor.items()})
    k_terbaik = max(skor, key=skor.get)
    print("Jumlah klaster terpilih:", k_terbaik)
    d["klaster"] = KMeans(n_clusters=k_terbaik, n_init=10, random_state=SEED).fit_predict(Z)
    print("\nKlaster dan kata khasnya:")
    for k in range(k_terbaik):
        idx = np.where(d["klaster"] == k)[0]
        rata = np.asarray(X[idx].mean(axis=0)).ravel()
        print(f"  K{k} ({len(idx)} artikel): " + ", ".join(istilah[np.argsort(rata)[::-1][:8]]))
        for j in idx[:2]:
            print("      contoh:", d.loc[j, "judul"][:80])
    d[["id", "klaster"]].to_csv("hasil_klaster.csv", index=False)
    print("\nTersimpan: hasil_klaster.csv")


def bagian_lda(d):
    cv = CountVectorizer(max_df=0.5, min_df=5)
    C = cv.fit_transform(d["isi_olah"])
    kata_cv = np.array(cv.get_feature_names_out())
    pilihan = {}
    for t in RANGE_TOPIK:
        lda = LatentDirichletAllocation(n_components=t, random_state=SEED,
                                        learning_method="batch", max_iter=20).fit(C)
        pilihan[t] = (lda.perplexity(C), lda)
    print("Perplexity LDA (makin kecil makin baik):", {t: round(v[0]) for t, v in pilihan.items()})
    t_terbaik = min(pilihan, key=lambda t: pilihan[t][0])
    lda = pilihan[t_terbaik][1]
    d["topik"] = lda.transform(C).argmax(axis=1)
    print(f"Jumlah topik terpilih: {t_terbaik}\n")
    for t, komp in enumerate(lda.components_):
        print(f"  T{t} ({int((d['topik'] == t).sum())} artikel): "
              + ", ".join(kata_cv[np.argsort(komp)[::-1][:10]]))
    d[["id", "topik"]].to_csv("hasil_topik.csv", index=False)
    print("\nTersimpan: hasil_topik.csv")


def bagian_grafik(d):
    d = d.merge(pd.read_csv("hasil_klaster.csv"), on="id").merge(pd.read_csv("hasil_topik.csv"), on="id")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    d["klaster"].value_counts().sort_index().plot.bar(ax=ax[0], color="#4C78A8")
    ax[0].set_title("Jumlah artikel per klaster"); ax[0].set_xlabel("Klaster")
    d["topik"].value_counts().sort_index().plot.bar(ax=ax[1], color="#F58518")
    ax[1].set_title("Jumlah artikel per topik (LDA)"); ax[1].set_xlabel("Topik")
    plt.tight_layout(); plt.savefig("grafik_klaster.png", dpi=150); plt.close()

    pd.crosstab(d["tahun"], d["topik"], normalize="index").plot(
        kind="bar", stacked=True, figsize=(9, 4), colormap="tab10")
    plt.title("Proporsi topik berita karhutla per tahun"); plt.ylabel("Proporsi")
    plt.legend(title="Topik", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout(); plt.savefig("grafik_topik.png", dpi=150); plt.close()

    d.drop(columns=["isi_olah"]).to_csv("berita_topik.csv", index=False, encoding="utf-8")
    print("Tersimpan: berita_topik.csv, grafik_klaster.png, grafik_topik.png")


BAGIAN = {"tfidf": bagian_tfidf, "klaster": bagian_klaster, "lda": bagian_lda, "grafik": bagian_grafik}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in BAGIAN:
        sys.exit(__doc__)
    BAGIAN[sys.argv[1]](muat())