import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

daftar_file = ["chirps_daily.csv", "era5land_daily.csv", "suhu.csv"]

for nama_file in daftar_file:
    print("=" * 60)
    print("FILE:", nama_file)
    print("=" * 60)

    try:
        data = pd.read_csv(nama_file)
    except Exception as e:
        print("GAGAL dibuka:", e)
        continue

    print("Jumlah baris dan kolom:", data.shape)
    print("Nama kolom:", list(data.columns))
    print()
    print(data.head(5))
    print()
    print(data.tail(5))
    print()