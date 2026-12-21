import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, spearmanr, wilcoxon

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
ASPEK = ["informatif", "koheren", "fakta"]

d = pd.read_csv("nilai_gabungan.csv")
k = pd.read_csv("kunci_manual_bulanan.csv")
d = d.merge(k, on=["no", "huruf"], how="left")
assert d["sistem"].notna().all(), "ada nomor/huruf yang tidak ketemu di kunci"
d["skor"] = d[ASPEK].mean(axis=1)


def qwk(a, b, n=5):
    O = np.zeros((n, n))
    for x, y in zip(a, b):
        O[x - 1, y - 1] += 1
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    W = np.array([[(i - j) ** 2 for j in range(n)] for i in range(n)]) / (n - 1) ** 2
    return 1 - (W * O).sum() / (W * E).sum()


w = d.pivot(index=["no", "huruf"], columns="penilai", values=ASPEK)
baris = []
for a in ASPEK:
    for p, q in combinations(sorted(d["penilai"].unique()), 2):
        x, y = w[a][p].values, w[a][q].values
        baris.append({"aspek": a, "pasangan": f"{p}-{q}", "spearman": round(spearmanr(x, y)[0], 2),
                      "kappa_berbobot": round(qwk(x, y), 2), "selisih<=1": round((abs(x - y) <= 1).mean(), 2)})
kes = pd.DataFrame(baris)
kes.to_csv("hasil_kesepakatan.csv", index=False)
print("=== Kesepakatan antar penilai ===")
print(kes.to_string(index=False))
print("(kappa berbobot: 0,4-0,6 sedang; 0,6-0,8 baik)\n")

m = d.groupby(["no", "sistem"])[ASPEK + ["skor"]].mean().reset_index()
urut = m.groupby("sistem")["skor"].mean().sort_values(ascending=False).index
print("=== Skor rata-rata per sistem (12 bulan) ===")
tabel = m.groupby("sistem")[ASPEK + ["skor"]].mean().loc[urut].round(2)
print(tabel.to_string())
tabel.to_csv("hasil_penilaian_sistem.csv")

wide = m.pivot(index="no", columns="sistem", values="skor")
print("\n=== Uji beda antar sistem (n = %d bulan) ===" % len(wide))
f = friedmanchisquare(*[wide[c] for c in wide.columns])
print(f"Friedman (semua sistem sekaligus): p = {f.pvalue:.3f}")
uji = []
for a, b in combinations(wide.columns, 2):
    try:
        p = wilcoxon(wide[a], wide[b]).pvalue
    except ValueError:
        p = 1.0
    uji.append({"sistem_1": a, "sistem_2": b, "selisih_rata2": round((wide[a] - wide[b]).mean(), 2), "p_wilcoxon": round(p, 3)})
uji = pd.DataFrame(uji).sort_values("p_wilcoxon")
uji.to_csv("hasil_penilaian_uji.csv", index=False)
print(uji.head(10).to_string(index=False))
print("(dengan n=12, uji ini lemah; baca sebagai arah, bukan bukti)")