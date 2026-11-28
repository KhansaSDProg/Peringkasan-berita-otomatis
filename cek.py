import pandas as pd

data = pd.read_csv("firms_raw.gnumeric")
print("berhasil dibuka")

print("Jumlah baris dan kolom:", data.shape)
print("Nama kolom:", list(data.columns))
print(data.head())

print()
print("Kolom yang kosong:")
kosong = data.isna().sum()
print(kosong[kosong > 0])
print()
tanggal = pd.to_datetime(data["acq_date"], errors="coerce")
print("Tanggal paling awal:", tanggal.min())
print("Tanggal paling akhir:", tanggal.max())
print()
print("Jenis sensor:")
print(data["instrument"].value_counts())
