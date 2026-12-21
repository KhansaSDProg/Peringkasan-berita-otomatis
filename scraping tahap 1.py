import os
import sys
import time
import urllib.parse
from datetime import date

import feedparser
import pandas as pd

KATA_KUNCI_UMUM = ['karhutla', '"kebakaran hutan"']      # pencarian tanpa batasan situs
MAKS_UMUM = 10                                           # tautan 'umum' per bulan
SITUS_MEDIA = [                                          # media berita yang dicari satu-satu
    # Tempo, Tribun, dan kumparan dibuang: pada uji sebelumnya semuanya diblokir.
    "kompas.com", "detik.com", "cnnindonesia.com", "antaranews.com",
    "mongabay.co.id", "liputan6.com", "republika.co.id", "suara.com",
    "merdeka.com", "okezone.com", "jawapos.com", "cnbcindonesia.com",
]
MAKS_PER_SITUS = 4                                       # tautan per situs per bulan
JEDA_DETIK = 2               # jeda antar permintaan (sopan terhadap server)
FILE_KELUAR = "tautan.csv"
FILE_VOLUME = "volume_bulanan.csv"   # jumlah tautan ditemukan per bulan dan kueri

feedparser.USER_AGENT = "Mozilla/5.0 (tugas kuliah pemrosesan teks)"


def daftar_bulan(awal, akhir):
    """'2026-08','2026-10' -> [(2026,8),(2026,9),(2026,10)]"""
    ta, ba = map(int, awal.split("-"))
    tb, bb = map(int, akhir.split("-"))
    hasil, t, b = [], ta, ba
    while (t, b) <= (tb, bb):
        hasil.append((t, b))
        b += 1
        if b == 13:
            t, b = t + 1, 1
    return hasil


def rentang_tanggal(tahun, bulan):
    awal = date(tahun, bulan, 1)
    akhir = date(tahun + 1, 1, 1) if bulan == 12 else date(tahun, bulan + 1, 1)
    return awal.isoformat(), akhir.isoformat()


def entri_ke_baris(feed, bulan_label):
    """Ubah hasil feedparser menjadi list baris (dict)."""
    baris = []
    for e in feed.entries:
        sumber = e.get("source", {})
        baris.append({
            "bulan": bulan_label,
            "judul": e.get("title", ""),
            "tanggal": e.get("published", ""),
            "sumber": sumber.get("title", "") if hasattr(sumber, "get") else "",
            "url_google": e.get("link", ""),
        })
    return baris


def ambil_satu(kata, awal, akhir, bulan_label, situs=None):
    filter_situs = f" site:{situs}" if situs else ""
    q = f"{kata}{filter_situs} after:{awal} before:{akhir}"
    url = ("https://news.google.com/rss/search?q=" + urllib.parse.quote(q)
           + "&hl=id&gl=ID&ceid=ID:id")
    feed = feedparser.parse(url)
    baris = entri_ke_baris(feed, bulan_label)
    for b in baris:
        b["kueri"] = situs or "umum"
    return baris


def kumpulkan_bulan(label, awal, akhir):
    """Satu bulan: sedikit tautan 'umum' + beberapa tautan per situs media.
    Mengembalikan (tabel_tautan, statistik_volume). statistik_volume mencatat
    berapa tautan DITEMUKAN sebelum dibatasi (ukuran volume pemberitaan)."""
    bagian = []
    stat = []

    umum = []
    for kata in KATA_KUNCI_UMUM:
        try:
            baris = ambil_satu(kata, awal, akhir, label)
            stat.append({"bulan": label, "kueri": f"umum:{kata}", "n_ditemukan": len(baris)})
            umum += baris
        except Exception as e:
            print(f"  [gagal] {label} umum '{kata}': {e}")
        time.sleep(JEDA_DETIK)
    if umum:
        bagian.append(pd.DataFrame(umum).drop_duplicates("url_google").head(MAKS_UMUM))

    for situs in SITUS_MEDIA:
        try:
            baris = ambil_satu("karhutla", awal, akhir, label, situs=situs)
            stat.append({"bulan": label, "kueri": situs, "n_ditemukan": len(baris)})
        except Exception as e:
            print(f"  [gagal] {label} {situs}: {e}")
            baris = []
        if baris:
            bagian.append(pd.DataFrame(baris).drop_duplicates("url_google").head(MAKS_PER_SITUS))
        time.sleep(JEDA_DETIK)

    if not bagian:
        return pd.DataFrame(), stat
    return pd.concat(bagian, ignore_index=True).drop_duplicates("url_google"), stat


def main():
    if len(sys.argv) == 3:
        awal_arg, akhir_arg = sys.argv[1], sys.argv[2]
    elif len(sys.argv) == 1:
        awal_arg = akhir_arg = "2026-08"
        print("Tanpa argumen: memakai bulan tes 2026-08. "
              "Untuk bulan lain: python 01_ambil_tautan.py 2026-09 2026-10")
    else:
        sys.exit(__doc__)
    bulan_list = daftar_bulan(awal_arg, akhir_arg)

    def simpan(df_baru, stat_baru):
        """Gabung ke file yang ada, lalu tulis. Dipanggil setelah TIAP bulan."""
        if len(df_baru):
            lama = pd.read_csv(FILE_KELUAR) if os.path.exists(FILE_KELUAR) else pd.DataFrame()
            gab = pd.concat([lama, df_baru], ignore_index=True).drop_duplicates(subset="url_google")
            gab.to_csv(FILE_KELUAR, index=False, encoding="utf-8")
        if stat_baru:
            baru = pd.DataFrame(stat_baru)
            if os.path.exists(FILE_VOLUME):
                baru = pd.concat([pd.read_csv(FILE_VOLUME), baru], ignore_index=True)
            baru.drop_duplicates(["bulan", "kueri"], keep="last").to_csv(
                FILE_VOLUME, index=False, encoding="utf-8")

    for tahun, bulan in bulan_list:
        label = f"{tahun}-{bulan:02d}"
        awal, akhir = rentang_tanggal(tahun, bulan)
        df, stat = kumpulkan_bulan(label, awal, akhir)
        simpan(df, stat)
        total_ditemukan = sum(x["n_ditemukan"] for x in stat if x["kueri"] != "umum:\"kebakaran hutan\"")
        print(f"{label}: {len(df)} tautan diambil | {total_ditemukan} ditemukan (volume) | tersimpan", flush=True)

    n = len(pd.read_csv(FILE_KELUAR)) if os.path.exists(FILE_KELUAR) else 0
    print(f"\nSelesai. {FILE_KELUAR} berisi {n} tautan; volume di {FILE_VOLUME}")


if __name__ == "__main__":
    main()