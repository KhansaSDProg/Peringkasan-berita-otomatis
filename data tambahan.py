import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta

import pandas as pd

TAHUN_MULAI = 2021
JEDA_DETIK = 4.0
FOLDER_MENTAH = "cuaca_mentah"
URL = "https://archive-api.open-meteo.com/v1/archive"

# (lintang, bujur) titik wakil di wilayah rawan karhutla / gambut
TITIK = {
    "Riau": [(0.53, 101.45), (0.33, 101.87), (1.67, 101.45)],
    "Jambi": [(-1.61, 103.61), (-0.82, 103.48), (-2.30, 102.70)],
    "Sumatera Selatan": [(-2.98, 104.76), (-3.40, 104.83), (-2.88, 103.85)],
    "Kalimantan Barat": [(-0.03, 109.33), (-1.83, 109.98), (0.07, 111.49)],
    "Kalimantan Tengah": [(-2.21, 113.92), (-2.53, 112.95), (-3.00, 114.38)],
    "Kalimantan Selatan": [(-3.32, 114.59), (-2.58, 115.38), (-3.80, 114.77)],
    "Kalimantan Timur": [(-0.50, 117.15), (-1.24, 116.83), (0.50, 117.15)],
}


def unduh(lat, lon, awal, akhir):
    """Satu permintaan per jam. Kalau ditolak, balasannya kosong, atau berisi pesan batas
    pemakaian, tunggu lalu coba lagi (batas Open-Meteo bisa per menit, per jam, atau per hari)."""
    q = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon, "start_date": awal, "end_date": akhir,
        "hourly": "precipitation,relative_humidity_2m", "timezone": "Asia/Jakarta",
    })
    for percobaan in range(8):
        alasan = ""
        try:
            with urllib.request.urlopen(f"{URL}?{q}", timeout=90) as r:
                isi = r.read().decode("utf-8")
            data = json.loads(isi) if isi.strip() else None
            if data is None:
                alasan = "balasan kosong"
            elif data.get("error"):
                alasan = f"ditolak server: {data.get('reason', data)}"
            elif "hourly" not in data:
                alasan = "balasan tidak berisi data per jam"
            else:
                return data
        except urllib.error.HTTPError as e:
            alasan = f"HTTP {e.code}"
            if e.code not in (429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            alasan = f"gangguan ({e})"
        tunggu = min(60 * (percobaan + 1), 600)
        print(f"   {alasan}; tunggu {tunggu} detik lalu coba lagi "
              f"(percobaan {percobaan + 1}/8)", flush=True)
        time.sleep(tunggu)
    raise RuntimeError("gagal mengunduh setelah 8 percobaan. Jalankan lagi nanti; "
                       "bagian yang sudah terunduh tidak diulang.")


def ke_harian(data):
    """Data per jam -> tabel harian (hujan = jumlah, rh = rata-rata)."""
    h = data["hourly"]
    d = pd.DataFrame({"waktu": pd.to_datetime(h["time"]),
                      "hujan": h["precipitation"], "rh": h["relative_humidity_2m"]})
    d["tanggal"] = d["waktu"].dt.date
    return d.groupby("tanggal").agg(hujan=("hujan", "sum"), rh=("rh", "mean")).reset_index()


def hari_kering_beruntun(seri_kering):
    maks = sekarang = 0
    for k in seri_kering:
        sekarang = sekarang + 1 if k else 0
        maks = max(maks, sekarang)
    return maks


def rangkum_bulanan(harian):
    """harian: kolom tanggal, provinsi, hujan, rh (sudah dirata-rata antar titik)."""
    harian = harian.sort_values(["provinsi", "tanggal"]).copy()
    harian["bulan"] = pd.to_datetime(harian["tanggal"]).dt.strftime("%Y-%m")
    harian["kering"] = harian["hujan"] < 1.0
    baris = []
    for (prov, bln), g in harian.groupby(["provinsi", "bulan"]):
        baris.append({
            "bulan": bln, "provinsi": prov,
            "curah_hujan_mm": round(g["hujan"].sum(), 1),
            "rh_persen": round(g["rh"].mean(), 1),
            "hari_kering": int(g["kering"].sum()),
            "cdd_maks": hari_kering_beruntun(g["kering"]),
            "n_hari": len(g),
        })
    return pd.DataFrame(baris)


def main():
    os.makedirs(FOLDER_MENTAH, exist_ok=True)
    akhir_data = date.today() - timedelta(days=7)          # ERA5 tertunda sekitar 5 hari
    semua = []
    total = sum(len(v) for v in TITIK.values()) * (akhir_data.year - TAHUN_MULAI + 1)
    n = 0
    for prov, titik in TITIK.items():
        per_titik = []
        for i, (lat, lon) in enumerate(titik, 1):
            bagian = []
            for tahun in range(TAHUN_MULAI, akhir_data.year + 1):
                n += 1
                berkas = os.path.join(FOLDER_MENTAH, f"{prov.replace(' ', '_')}_{i}_{tahun}.json")
                awal = f"{tahun}-01-01"
                akhir = min(date(tahun, 12, 31), akhir_data).isoformat()
                if os.path.exists(berkas):
                    data = json.load(open(berkas, encoding="utf-8"))
                else:
                    print(f"[{n}/{total}] {prov} titik {i} tahun {tahun}", flush=True)
                    data = unduh(lat, lon, awal, akhir)
                    json.dump(data, open(berkas, "w", encoding="utf-8"))
                    time.sleep(JEDA_DETIK)
                bagian.append(ke_harian(data))
            per_titik.append(pd.concat(bagian, ignore_index=True))
        # rata-ratakan 3 titik per hari
        g = pd.concat(per_titik).groupby("tanggal").agg(hujan=("hujan", "mean"), rh=("rh", "mean")).reset_index()
        g["provinsi"] = prov
        semua.append(g)
        print(f"  selesai: {prov}", flush=True)

    harian = pd.concat(semua, ignore_index=True)
    bulanan = rangkum_bulanan(harian)
    harian.rename(columns={"hujan": "curah_hujan_mm", "rh": "rh_persen"}).round(2)[
        ["tanggal", "provinsi", "curah_hujan_mm", "rh_persen"]
    ].to_csv("cuaca_harian.csv", index=False)
    bulanan.to_csv("cuaca_bulanan.csv", index=False)
    print(f"\nTersimpan: cuaca_bulanan.csv ({len(bulanan)} baris), cuaca_harian.csv ({len(harian)} baris)")
    print("Bulan terakhir mungkin belum penuh (lihat kolom n_hari).")
    print("\nContoh Riau:")
    print(bulanan[bulanan["provinsi"] == "Riau"].tail(6).to_string(index=False))


if __name__ == "__main__":
    main()