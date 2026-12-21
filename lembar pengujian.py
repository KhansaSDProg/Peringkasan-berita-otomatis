import textwrap

import pandas as pd

d = pd.read_csv("sampel_manual_bulanan.csv")
NAMA_BULAN = {"01": "Januari", "02": "Februari", "03": "Maret", "04": "April", "05": "Mei",
              "06": "Juni", "07": "Juli", "08": "Agustus", "09": "September", "10": "Oktober",
              "11": "November", "12": "Desember"}

baris = [
    "LEMBAR PENILAIAN RINGKASAN BERITA KARHUTLA",
    "Nama penilai: ______________________",
    "",
    "CARA MENGISI",
    "Untuk setiap bulan ada 4 ringkasan (A, B, C, D). Baca satu per satu, lalu isi nilai 1 sampai 5",
    "(1 = sangat buruk, 5 = sangat baik) pada tiga hal berikut:",
    "  informatif : apakah ringkasan menangkap kejadian utama bulan itu?",
    "  koheren    : apakah kalimatnya nyambung dan enak dibaca?",
    "  fakta      : apakah nama tempat dan angkanya masuk akal dan tidak menyesatkan?",
    "Isi angka di garis bawah. Jangan menebak metodenya dan jangan berdiskusi dengan penilai lain.",
    "",
]
for _, r in d.iterrows():
    tahun, bln = str(r["bulan"]).split("-")
    baris += ["=" * 78, f"NO {int(r['no'])}  |  {NAMA_BULAN.get(bln, bln)} {tahun}", "=" * 78, ""]
    for h in "ABCD":
        baris.append(f"RINGKASAN {h}")
        baris += textwrap.wrap(str(r[f"ringkasan_{h}"]), width=76, initial_indent="  ",
                               subsequent_indent="  ")
        baris += [f"  NILAI {h}  ->  informatif: __   koheren: __   fakta: __", ""]

open("lembar_penilaian.txt", "w", encoding="utf-8").write("\n".join(baris))
print(f"Tersimpan: lembar_penilaian.txt ({len(d)} bulan x 4 ringkasan)")