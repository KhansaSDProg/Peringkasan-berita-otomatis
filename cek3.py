import glob
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

file_data = glob.glob("dataset_gabung*.parquet")[0]
print("File:", file_data)
data = pd.read_parquet(file_data)

print("Jumlah baris dan kolom:", data.shape)
print()
print("Nama kolom:")
print(list(data.columns))
print()
print(data.head(5))
print()
print(data.tail(5))

print()
print("=" * 60)
print("ISI FILE QC")
print("=" * 60)
file_qc = glob.glob("QC_gabungan*.json")[0]
print(open(file_qc, encoding="utf-8").read())