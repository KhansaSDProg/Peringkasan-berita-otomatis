import os
import sys
import time

import pandas as pd
import trafilatura

try:
    from googlenewsdecoder import gnewsdecoder
except ImportError:
    gnewsdecoder = None

FILE_MASUK = "tautan.csv"
FILE_KELUAR = "berita_karhutla.csv"
BULAN_MULAI = "2021-01"      # hanya tautan dari bulan ini ke atas yang diambil isinya
MIN_KARAKTER = 300           # artikel lebih pendek dianggap gagal / bukan artikel
JEDA_DETIK = 1.5
SIMPAN_TIAP = 20


def ekstrak_isi(html):
    """Ambil teks artikel dari HTML (buang menu, iklan, komentar)."""
    if not html:
        return ""
    teks = trafilatura.extract(
        html, include_comments=False, include_tables=False, favor_precision=True
    )
    return (teks or "").strip()


def url_asli(url_google):
    """Tautan Google News adalah tautan pengalihan; ubah ke tautan portal aslinya.
    Mengembalikan (url, alasan_gagal). alasan_gagal kosong kalau berhasil."""
    if "news.google.com" not in url_google:
        return url_google, ""
    if gnewsdecoder is None:
        return "", "googlenewsdecoder belum terpasang"
    try:
        hasil = gnewsdecoder(url_google, interval=1)
    except Exception as e:
        return "", f"decoder error: {e}"
    # versi paket berbeda memakai kunci 'success' atau 'status'
    ok = hasil.get("success", hasil.get("status", False))
    if ok and hasil.get("decoded_url"):
        return hasil["decoded_url"], ""
    return "", f"decoder gagal: {hasil.get('message', hasil)}"


def main():
    batas = int(sys.argv[1]) if len(sys.argv) > 1 else None
    tautan = pd.read_csv(FILE_MASUK)
    tautan = tautan[tautan["bulan"] >= BULAN_MULAI]   # teks 'YYYY-MM' bisa dibandingkan langsung
    print(f"Tautan sejak {BULAN_MULAI}: {len(tautan)}")
    # Urutan diacak (hasil sama tiap kali) supaya kalau dihentikan di tengah,
    # artikel yang terambil tetap tersebar di semua tahun, bukan hanya tahun awal.
    tautan = tautan.sample(frac=1, random_state=42).reset_index(drop=True)
    if batas:
        tautan = tautan.head(batas)

    sudah, baris = set(), []
    if os.path.exists(FILE_KELUAR):
        try:
            hasil = pd.read_csv(FILE_KELUAR)
            if "url_google" in hasil.columns:
                sudah = set(hasil["url_google"])
                baris = hasil.to_dict("records")
        except pd.errors.EmptyDataError:
            pass  # file hasil percobaan sebelumnya kosong

    if gnewsdecoder is None:
        print("PERINGATAN: googlenewsdecoder belum terpasang. Jalankan:"
              "  python -m pip install googlenewsdecoder")

    berhasil = gagal = 0
    for i, r in tautan.iterrows():
        if r["url_google"] in sudah:
            continue
        url, alasan = url_asli(r["url_google"])
        isi = ""
        if url:
            try:
                html = trafilatura.fetch_url(url)
                if not html:
                    alasan = "halaman tidak bisa diunduh (diblokir / timeout)"
                else:
                    isi = ekstrak_isi(html)
                    if len(isi) < MIN_KARAKTER:
                        alasan = f"teks terlalu pendek ({len(isi)} karakter)"
            except Exception as e:
                alasan = f"fetch error: {e}"
        if len(isi) >= MIN_KARAKTER:
            baris.append({
                "bulan": r["bulan"], "judul": r["judul"], "tanggal": r["tanggal"],
                "sumber": r["sumber"], "url": url, "url_google": r["url_google"],
                "isi": isi,
            })
            berhasil += 1
        else:
            gagal += 1
            print(f"   gagal: {alasan} | {str(r['sumber'])[:30]}", flush=True)
        sudah.add(r["url_google"])
        print(f"[{i + 1}/{len(tautan)}] berhasil={berhasil} gagal={gagal}", flush=True)
        if (berhasil + gagal) % SIMPAN_TIAP == 0:
            pd.DataFrame(baris).to_csv(FILE_KELUAR, index=False, encoding="utf-8")
        time.sleep(JEDA_DETIK)

    pd.DataFrame(baris).to_csv(FILE_KELUAR, index=False, encoding="utf-8")
    print(f"\nSelesai. Tersimpan {len(baris)} artikel di {FILE_KELUAR}")


if __name__ == "__main__":
    main()