import re
import sys

import pandas as pd

FILE_MASUK = "berita_karhutla.csv"
FILE_KELUAR = "berita_bersih.csv"
BULAN_MULAI = "2021-01"

# ---------------------------------------------------------------- TAHAP 1: pembersihan
POLA_URL = re.compile(r"https?://\S+|www\.\S+")
POLA_TAG = re.compile(r"<[^>]+>")
# baris pengantar/penutup yang bukan isi berita (satu baris penuh dibuang)
POLA_BARIS_SAMPAH = re.compile(
    r"^\s*(baca juga|baca selengkapnya|simak juga|sumber|editor|penulis|reporter|"
    r"foto|ilustrasi|copyright|hak cipta|advertisement|iklan)\s*[:\-].*$",
    flags=re.IGNORECASE | re.MULTILINE,
)
# pemberitahuan hak cipta (mis. ANTARA: "Dilarang keras mengambil konten ... crawling ...")
POLA_HAK_CIPTA = re.compile(
    r"[^.\n]*(?:dilarang keras|crawling|pengindeksan otomatis|indeks otomatis|"
    r"tanpa izin tertulis|hak cipta dilindungi)[^.\n]*\.?|copyright\s*©[^\n]*",
    flags=re.IGNORECASE,
)
POLA_SPASI = re.compile(r"[ \t ]+")


def bersihkan(teks):
    """Tahap 1: buang tautan, tag HTML, baris sampah, spasi berlebih."""
    teks = str(teks)
    teks = POLA_URL.sub(" ", teks)
    teks = POLA_TAG.sub(" ", teks)
    teks = POLA_BARIS_SAMPAH.sub("", teks)
    teks = POLA_HAK_CIPTA.sub("", teks)
    teks = POLA_SPASI.sub(" ", teks)
    teks = re.sub(r"\n\s*\n+", "\n", teks)       # baris kosong beruntun jadi satu
    return teks.strip()


# ---------------------------------------------------------------- TAHAP 2: ekstraksi
# angka gaya Indonesia: 1.200 / 1.200,5 / 2,5 / 300 ; boleh diikuti 'ribu' atau 'juta'
POLA_LUAS = re.compile(
    r"(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?)\s*(juta|ribu)?\s*(?:hektare|hektar|ha)\b",
    flags=re.IGNORECASE,
)


def angka_indonesia(s):
    """'1.200,5' -> 1200.5 ; '2,5' -> 2.5 ; '300' -> 300.0"""
    return float(s.replace(".", "").replace(",", "."))


def ambil_luas(teks):
    """Semua luas (dalam hektare) yang disebut di teks."""
    hasil = []
    for angka, skala in POLA_LUAS.findall(teks):
        nilai = angka_indonesia(angka)
        if skala.lower() == "juta":
            nilai *= 1_000_000
        elif skala.lower() == "ribu":
            nilai *= 1_000
        hasil.append(nilai)
    return hasil


# DKI Jakarta sengaja tidak dimasukkan: hampir semua berita bertanggal "Jakarta, ..."
PROVINSI = [
    "Aceh", "Sumatera Utara", "Sumatera Barat", "Riau", "Jambi", "Sumatera Selatan",
    "Bengkulu", "Lampung", "Kepulauan Bangka Belitung", "Bangka Belitung", "Kepulauan Riau",
    "Jawa Barat", "Jawa Tengah", "Yogyakarta", "Jawa Timur", "Banten", "Bali",
    "Nusa Tenggara Barat", "Nusa Tenggara Timur",
    "Kalimantan Barat", "Kalimantan Tengah", "Kalimantan Selatan",
    "Kalimantan Timur", "Kalimantan Utara",
    "Sulawesi Utara", "Sulawesi Tengah", "Sulawesi Selatan", "Sulawesi Tenggara",
    "Sulawesi Barat", "Gorontalo", "Maluku Utara", "Maluku",
    "Papua Barat Daya", "Papua Barat", "Papua Selatan", "Papua Tengah",
    "Papua Pegunungan", "Papua",
]
SINGKATAN = {"Bangka Belitung": "Kepulauan Bangka Belitung"}
# nama terpanjang dicoba dulu, supaya 'Kalimantan Tengah' tidak terbaca sebagai bagian lain
POLA_PROV = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, PROVINSI), key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)
_BAKU = {p.lower(): p for p in PROVINSI}


def ambil_provinsi(teks):
    """Provinsi yang paling sering disebut (kosong kalau tidak ada)."""
    hitung = {}
    for m in POLA_PROV.findall(teks):
        nama = _BAKU[m.lower()]
        nama = SINGKATAN.get(nama, nama)
        hitung[nama] = hitung.get(nama, 0) + 1
    if not hitung:
        return ""
    return max(hitung, key=hitung.get)


# ---------------------------------------------------------------- TAHAP 3: normalisasi
POLA_KATA_KUNCI = re.compile(
    r"karhutla|kebakaran\s+hutan(?:\s+dan\s+lahan)?|kebakaran\s+lahan|titik\s+api|hotspot|"
    r"titik\s+panas",
    flags=re.IGNORECASE,
)
POLA_KARHUTLA = re.compile(
    r"kebakaran\s+hutan\s+dan\s+lahan|kebakaran\s+hutan|kebakaran\s+lahan", flags=re.IGNORECASE
)


def normalisasi(teks):
    """Tahap 3: huruf kecil, seragamkan istilah, buang angka dan tanda baca."""
    t = teks.lower()
    t = POLA_KARHUTLA.sub("karhutla", t)       # satu istilah baku untuk TF-IDF
    t = re.sub(r"\btitik\s+panas\b", "hotspot", t)
    t = re.sub(r"[^a-z\s]", " ", t)            # sisakan huruf dan spasi
    t = re.sub(r"\s+", " ", t)
    return t.strip()


# ---------------------------------------------------------------- utama
def proses(d):
    d = d.copy()
    d["isi_bersih"] = d["isi"].map(bersihkan)
    luas = d["isi_bersih"].map(ambil_luas)
    d["n_luas"] = luas.map(len)
    d["luas_ha_maks"] = luas.map(lambda x: max(x) if x else None)
    d["provinsi"] = d["isi_bersih"].map(ambil_provinsi)
    d["n_kata_kunci"] = d["isi_bersih"].map(lambda t: len(POLA_KATA_KUNCI.findall(t)))
    d["relevan"] = d["n_kata_kunci"] >= 2      # menyebut karhutla minimal 2 kali
    d["isi_norm"] = d["isi_bersih"].map(normalisasi)
    return d


def main():
    d = pd.read_csv(FILE_MASUK)
    d = d[d["bulan"] >= BULAN_MULAI].reset_index(drop=True)
    uji = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if uji:
        d = d.head(uji)
    hasil = proses(d)

    if uji:
        for _, r in hasil.iterrows():
            print("=" * 70)
            print(r["judul"][:90])
            print("luas_ha_maks:", r["luas_ha_maks"], "| n_luas:", r["n_luas"],
                  "| provinsi:", r["provinsi"] or "-", "| kata kunci:", r["n_kata_kunci"])
            print("SEBELUM:", str(r["isi"])[:200].replace("\n", " "))
            print("SESUDAH:", r["isi_norm"][:200])
        return

    hasil.to_csv(FILE_KELUAR, index=False, encoding="utf-8")
    print(f"Tersimpan: {FILE_KELUAR} ({len(hasil)} artikel)")
    print("Relevan (>=2 kata kunci):", int(hasil["relevan"].sum()))
    print("Ada luas lahan          :", int((hasil["n_luas"] > 0).sum()))
    print("Ada provinsi            :", int((hasil["provinsi"] != "").sum()))
    print("\nProvinsi terbanyak:")
    print(hasil.loc[hasil["provinsi"] != "", "provinsi"].value_counts().head(10).to_string())


if __name__ == "__main__":
    main()