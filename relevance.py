import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 90)

d = pd.read_csv("berita_bersih.csv")
d["tahun"] = d["bulan"].str[:4]
print("Jumlah artikel:", len(d))

# 1. Sebaran jumlah kata kunci karhutla per artikel
grup = pd.cut(d["n_kata_kunci"], [-1, 0, 1, 4, 9, 10_000],
              labels=["0", "1", "2-4", "5-9", "10+"])
print("\nJumlah kata kunci per artikel:")
print(grup.value_counts().sort_index().to_string())

# 2. Relevan per tahun (ambang >=2 dan ambang >=5)
t = d.groupby("tahun").agg(
    artikel=("judul", "size"),
    relevan_2=("n_kata_kunci", lambda s: int((s >= 2).sum())),
    relevan_5=("n_kata_kunci", lambda s: int((s >= 5).sum())),
)
print("\nPer tahun:")
print(t.to_string())

# 3. Provinsi hanya dari artikel relevan (>=2)
r = d[d["n_kata_kunci"] >= 2]
print("\nProvinsi terbanyak (hanya artikel relevan):")
print(r.loc[r["provinsi"].notna(), "provinsi"].value_counts().head(10).to_string())
print("Relevan yang punya luas lahan:", int((r["n_luas"] > 0).sum()), "dari", len(r))

# 4. Bulan dengan artikel relevan paling sedikit
pb = r.groupby("bulan").size().reindex(sorted(d["bulan"].unique()), fill_value=0)
print("\nRelevan per bulan: min", pb.min(), "| median", int(pb.median()), "| maks", pb.max())
print("Bulan paling sedikit:", pb.nsmallest(5).to_dict())

# 5. Contoh artikel yang TIDAK menyebut karhutla sama sekali
print("\nContoh judul tanpa kata kunci (noise):")
print(d.loc[d["n_kata_kunci"] == 0, ["judul", "sumber"]].sample(8, random_state=1).to_string(index=False))