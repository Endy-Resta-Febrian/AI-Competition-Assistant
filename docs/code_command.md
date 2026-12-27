# Menulis dan menjalankan kode: `/code`

Model kode (profil `code`, OmniCoder 9B) menulis skrip pendek, lalu asisten
menjalankannya dan mengirim errornya balik ke model sampai berhasil. Model
**tidak** menulis pipeline dari nol. Pembersihan data, encoding, validasi
silang, dan submission dikerjakan modul proyek yang sudah dites.

```
/code --train train.csv --target harga Bandingkan semua model dengan metrik mae
/code --train train.csv --test test.csv --sample-submission contoh.csv --target label Buat submission dengan macro_f1
/code                                    (bantuan)
```

Opsi ditulis **sebelum** permintaan. Path yang mengandung spasi diberi tanda kutip.

| Opsi | Arti |
|---|---|
| `--train FILE` | Data latih, wajib. Format: csv, tsv, xlsx, xls, parquet |
| `--test FILE` | Data test |
| `--sample-submission FILE` | Contoh submission. Kolom, ID, dan urutannya diikuti |
| `--target KOLOM` | Kolom jawaban. Sebaiknya selalu diisi |
| `--id KOLOM` | Kolom ID. Kalau kosong, dipakai kolom pertama contoh submission |
| `--rounds N` | Batas perbaikan otomatis, 0 sampai 6 (bawaan 3) |
| `--timeout MENIT` | Batas waktu saat memakai semua data (bawaan 30) |
| `--sample-only` | Coba di sampel saja. Skornya bukan skor akhir |

Di halaman chat perintahnya sama, dengan kartu konfirmasi seperti perintah lain.

## Urutannya

1. Model menerima nama kolom, tipe, jumlah nilai kosong, dan beberapa contoh nilai. Semuanya tetap di laptop.
2. Model menulis skrip, dan skrip itu ditampilkan.
3. Skrip diperiksa. Kode yang membuka file sendiri, menjalankan program, atau memakai pustaka lain ditolak.
4. Skrip dicoba di sekitar 2.000 baris. Kalau datanya memang kecil, langkah ini dilewati.
5. Kalau berhasil, skrip dijalankan di semua data.
6. Kalau ada error di langkah 2 sampai 5, baris yang salah dan pesannya dikirim ke model, lalu ulang.

## Hasil

Setiap permintaan mendapat folder baru `artifacts\code\TANGGAL_NAMA`:

| File | Isi |
|---|---|
| `script.py` | Skrip terakhir |
| `output.txt` | Keluaran saat berhasil |
| `submission.csv` | Submission, kalau diminta |
| `validation_summary.json` | Skor validasi silang |
| `percobaan\` | Semua versi skrip dan errornya. Kirim folder ini kalau butuh bantuan |
| `sampel\` | Hasil percobaan di sampel, jangan disubmit |

Skor dan submission juga masuk ke [catatan percobaan](run_log/README.md).
Untuk menjalankan ulang skrip, misalnya setelah kamu ubah sendiri (tanpa pemeriksaan
langkah 3, dan hasil lama di folder itu ditimpa):

```powershell
.\.venv\Scripts\python.exe -m src.code_assistant.run_script artifacts\code\NAMA_FOLDER
```

## Fungsi yang dipakai skrip

Semua ada di `src/code_assistant/kit.py`:

| Fungsi | Modul di baliknya |
|---|---|
| `kit.load` | Membaca `train`, `test`, atau `sample_submission` |
| `kit.cross_validate` | `src/dataset` (pemeriksaan kesiapan), `src/cleaning`, `src/training`, `src/evaluation` |
| `result.improve` | `src/code_assistant/improve.py`: menyetel dan menggabungkan model terbaik |
| `kit.save_submission`, `kit.save_table` | `src/submission`, ditambah pemeriksaan ID, jumlah baris, dan nilai kosong |

## Penyetelan dan penggabungan

Untuk submission atau permintaan skor terbaik, skrip memanggil `result.improve(minutes=5)`.
Sebut waktunya di permintaan kalau mau lebih lama:

```
/code --train train.csv --test test.csv --sample-submission contoh.csv --target label --timeout 60 Setel model 20 menit lalu buat submission dengan macro_f1
```

1. Tiga model terbaik dari perbandingan dicoba dengan setelan acak, bergantian, paling banyak 45 setelan.
   Setelan yang kalah di dua fold pertama langsung dihentikan.
2. Prediksi ketiganya digabung dengan bobot kelipatan 25%. Satu model saja juga boleh menang.
3. Hasilnya dipakai hanya kalau jelas lebih baik dari model terbaik sebelumnya: rata-rata kenaikannya
   lebih besar dari galat bakunya antar fold. Kalau tidak, model awal tetap dipakai. Di tabel namanya `disetel`.

Skor `disetel` dihitung dengan memilih setelan dan bobot dari fold lain, bukan dari fold
yang sedang dinilai, supaya tidak terlihat lebih bagus daripada kenyataannya.
Setelan dan bobot akhir dicetak dan disimpan di `validation_summary.json`.

* Waktunya paling banyak separuh sisa `--timeout`; sisanya untuk melatih di semua data.
  Pelatihan yang sedang berjalan diselesaikan dulu, jadi waktunya bisa lewat sedikit.
* Di percobaan sampel hanya 3 setelan yang dicoba, untuk memastikan skripnya jalan.
* Karena dibatasi waktu, laptop yang lebih cepat bisa mendapat setelan yang berbeda.
* Model buatan sendiri (dictionary) ikut digabung, tetapi setelannya tidak dicari.

## Kolom yang tidak dipakai

Kolom ID, teks bebas, tanggal, kolom yang isinya satu nilai, dan kolom yang namanya
mirip jawaban tidak dipakai sebagai fitur. Baris kembar, pencilan, dan kelas tidak
seimbang tetap dipakai. Semuanya ditulis sebagai `[catatan]`, jadi baca bagian itu.

## Batasan

* Hanya data tabel. Untuk banyak tabel yang saling terhubung pakai `/task`, untuk grafik pakai `/eda`.
* "Berhasil" berarti skrip jalan tanpa error, bukan berarti isinya benar. Baca skripnya.
* Tanpa penyetelan, model terbaik dipilih dari validasi silang yang sama, jadi skornya cenderung sedikit terlalu tinggi.
* Pemeriksaan skrip mencegah kesalahan model. Ini bukan pengaman terhadap kode yang sengaja dibuat jahat.
* Cek aturan lomba soal kode buatan AI sebelum submit.
