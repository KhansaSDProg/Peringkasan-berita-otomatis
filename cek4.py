import pandas as pd

data =pd.read_parquet(
    "dataset_gabungan_2026.parquet",
    columns=["date", "province", "n_hotspot", "precip_mm", "rh"],
)
data["date"] = pd.to_datetime(data["date"])

print("Periode:", data["date"].min(), "sampai", data["date"].max())
print()
print("Jumlah baris per provinsi:")
print(data["province"].value_counts())
print()
print("Titik api per provinsi:")
print(data.groupby("province")["n_hotspot"].sum().sort_values(ascending=False))
print()
print("Per bulan (titik api, rata-rata kelembapan, rata-rata curah hujan):")
per_bulan = data.groupby(data["date"].dt.to_period("M")).agg(
    titik_api=("n_hotspot", "sum"),
    rh_rata=("rh", "mean"),
    hujan_rata=("precip_mm", "mean"),
)
print(per_bulan)