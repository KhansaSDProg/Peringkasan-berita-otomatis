import pandas as pd

firms = pd.read_csv(
    "firms_raw.gnumeric",
    usecols=["acq_date", "instrument"],
    low_memory=False,
)
firms = firms[firms["instrument"] == "VIIRS"]
firms["bulan"] = pd.to_datetime(firms["acq_date"]).dt.to_period("M")
titik = firms.groupby("bulan").size().rename("titik_api")

oni = pd.read_csv("oni.csv")
peta = {"DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
        "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12}
bulan_oni = [f"{y}-{m:02d}" for y, m in zip(oni["YR"], oni["SEAS"].map(peta))]
oni.index = pd.PeriodIndex(bulan_oni, freq="M")

oni = oni["ANOM"].rename("oni")

gab = pd.concat([titik, oni], axis=1, join="inner")


def fase(x):
    if x >= 0.5:
        return "El Nino"
    if x <= -0.5:
        return "La Nina"
    return "Netral"


gab["fase"] = gab["oni"].apply(fase)

print("Titik api 12 bulan terakhir (semua wilayah di file FIRMS):")
print(titik.tail(12))
print()
print("Jumlah bulan per fase:")
print(gab["fase"].value_counts())
print()
print("Rata-rata titik api per bulan menurut fase:")
print(gab.groupby("fase")["titik_api"].mean().round(0))