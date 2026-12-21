import re
import sys

import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

FILE_MASUK = "berita_bersih.csv"
FILE_KELUAR = "berita_olah.csv"
BULAN_MULAI = "2021-01"
MIN_KATA_KALIMAT = 6      # kalimat lebih pendek dari ini dibuang (judul, sisa menu)
MAKS_KATA_KALIMAT = 80    # kalimat lebih panjang dari ini dibuang (biasanya daftar/sampah)

# ------------------------------------------------------------- TAHAP 4: tokenisasi
SINGKATAN = ["dr", "prof", "ir", "drs", "no", "hj", "h", "kh", "pt", "cv", "tbk", "dsb",
             "dll", "yth", "sdr", "bpk", "ibu", "ds", "kec", "kab", "kel", "jl", "rp", "st",
             "ltd", "inc", "sp", "mm", "kg", "km", "ha"]
POLA_SINGKATAN = re.compile(r"\b(" + "|".join(SINGKATAN) + r")\.", flags=re.IGNORECASE)
POLA_SAMPAH_KALIMAT = re.compile(
    r"\||\bwib\b|kali dibaca|baca juga|siaran pers|hak cipta|klik di sini|"
    r"bagikan|follow|subscribe|download|unduh|aplikasi|newsletter|crawling|izin tertulis",
    flags=re.IGNORECASE,
)


def pecah_kalimat(teks):
    """Pecah teks jadi kalimat. Titik pada singkatan (Dr., No.) dan angka (1.200)
    dilindungi dulu supaya tidak dianggap akhir kalimat."""
    t = POLA_SINGKATAN.sub(lambda m: m.group(1) + "§", teks)
    t = re.sub(r"(?<=\d)\.(?=\d)", "§", t)                  # 1.200 -> 1§200
    bagian = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“])|\n+", t)
    hasil = []
    for k in bagian:
        k = k.replace("§", ".").strip()
        n = len(k.split())
        if n < MIN_KATA_KALIMAT or n > MAKS_KATA_KALIMAT:
            continue
        if POLA_SAMPAH_KALIMAT.search(k):
            continue
        hasil.append(k)
    return hasil


# ------------------------------------------------- TAHAP 5: stopword dan stemming
STOPWORD_KHUSUS = {
    # sisa kepala/kaki artikel dan kata waktu yang tidak membawa makna topik
    "wib", "wita", "wit", "agt", "agustus", "januari", "februari", "maret", "april", "mei",
    "juni", "juli", "september", "oktober", "november", "desember", "senin", "selasa", "rabu",
    "kamis", "jumat", "sabtu", "minggu", "administrator", "admin", "kompas", "detik",
    "antara", "cnn", "liputan", "republika", "suara", "merdeka", "okezone", "jawapos",
    "cnbc", "mongabay", "com", "co", "id", "foto", "baca", "juga", "sumber", "editor",
    "reporter", "jakarta", "kata", "ujar", "kata", "menurut", "tersebut", "yaitu", "yakni",
    "sementara", "saat", "pihak", "hingga", "sebanyak", "sekitar", "kali", "dibaca",
}
_stop_sastrawi = set(StopWordRemoverFactory().get_stop_words())
STOPWORD = _stop_sastrawi | STOPWORD_KHUSUS
_stemmer = StemmerFactory().create_stemmer()
_cache = {}


def stem(kata):
    """Stemming dengan cache: kata yang sama tidak diproses ulang (jauh lebih cepat)."""
    if kata not in _cache:
        _cache[kata] = _stemmer.stem(kata)
    return _cache[kata]


def olah(teks_norm):
    """isi_norm -> kata dasar tanpa stopword, dipisah spasi."""
    kata = [k for k in teks_norm.split() if len(k) > 2 and k not in STOPWORD]
    kata = [stem(k) for k in kata]
    return " ".join(k for k in kata if len(k) > 2 and k not in STOPWORD)


def main():
    d = pd.read_csv(FILE_MASUK)
    d = d[(d["bulan"] >= BULAN_MULAI) & (d["relevan"])].reset_index(drop=True)
    n0 = len(d)
    d = d.drop_duplicates(subset="isi_norm").reset_index(drop=True)   # artikel kembar persis
    print(f"Artikel kembar persis dibuang: {n0 - len(d)}")
    uji = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if uji:
        d = d.head(uji)
    print(f"Memproses {len(d)} artikel relevan (stemming bisa beberapa menit)...", flush=True)

    kalimat = d["isi_bersih"].map(pecah_kalimat)
    d["n_kalimat"] = kalimat.map(len)
    d["kalimat"] = kalimat.map(lambda x: "|||".join(x))
    d["isi_olah"] = d["isi_norm"].map(olah)
    d["n_kata"] = d["isi_olah"].map(lambda t: len(t.split()))

    if uji:
        for _, r in d.iterrows():
            print("=" * 70)
            print(r["judul"][:90])
            print("n_kalimat:", r["n_kalimat"], "| n_kata (setelah stem):", r["n_kata"])
            print("KALIMAT 1-2:", " // ".join(r["kalimat"].split("|||")[:2])[:300])
            print("ISI_OLAH   :", r["isi_olah"][:250])
        return

    kol = ["bulan", "tanggal", "sumber", "judul", "provinsi", "luas_ha_maks", "n_luas",
           "n_kalimat", "kalimat", "n_kata", "isi_olah"]
    d[kol].to_csv(FILE_KELUAR, index=False, encoding="utf-8")
    print(f"Tersimpan: {FILE_KELUAR} ({len(d)} artikel)")
    print("Kalimat per artikel  : median", int(d['n_kalimat'].median()),
          "| min", int(d['n_kalimat'].min()), "| maks", int(d['n_kalimat'].max()))
    print("Artikel < 5 kalimat  :", int((d['n_kalimat'] < 5).sum()), "(sulit diringkas)")
    print("Kata unik (kosakata) :", len(set(" ".join(d['isi_olah']).split())))
    print("\nKata paling sering (setelah stopword+stem):")
    print(pd.Series(" ".join(d["isi_olah"]).split()).value_counts().head(20).to_string())


if __name__ == "__main__":
    main()