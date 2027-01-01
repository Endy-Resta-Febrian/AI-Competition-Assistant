# Menulis dan menjalankan kode: `/code`

Model kode (profil `code`, OmniCoder 9B) menulis skrip pendek, lalu asisten
menjalankannya dan mengirim errornya balik ke model sampai berhasil. Model
**tidak** menulis pipeline dari nol. Pembersihan data, encoding, validasi
silang, dan submission dikerjakan modul proyek yang sudah dites.

```
/code --train train.csv --target harga Bandingkan semua model dengan metrik mae
/code --train train.csv --test test.csv --sample-submission contoh.csv --target label Buat submission dengan macro_f1
/code lanjutkan, tambah fitur rasio harga dan luas
/code                                    (bantuan)
```

Opsi ditulis **sebelum** permintaan. Path yang mengandung spasi diberi tanda kutip.

| Opsi | Arti |
|---|---|
| `--train FILE` | Data latih, wajib kecuali saat melanjutkan. Format: csv, tsv, xlsx, xls, parquet |
| `--test FILE` | Data test. Wajib untuk submission; tanpa ini model hanya dibandingkan |
| `--sample-submission FILE` | Contoh submission. Kolom, ID, dan urutannya diikuti |
| `--table FILE` | Tabel tambahan, misalnya transaksi atau produk. Boleh diulang untuk beberapa file |
| `--key TABEL=KOLOM` | Kolom kunci sebuah tabel tambahan, kalau tidak ketemu otomatis. Boleh diulang |
| `--until TABEL=KOLOM` | Ringkas hanya baris yang tanggalnya sebelum kolom ini di train. `TABEL=semua` memakai semua baris |
| `--target KOLOM` | Kolom jawaban. Sebaiknya selalu diisi |
| `--id KOLOM` | Kolom ID. Kalau kosong, dipakai kolom pertama contoh submission |
| `--rounds N` | Batas perbaikan otomatis, 0 sampai 6 (bawaan 3) |
| `--timeout MENIT` | Batas waktu saat memakai semua data (bawaan 30) |
| `--continue` | Melanjutkan hasil terakhir, sama dengan menulis "lanjutkan" di awal permintaan |
| `--from FOLDER` | Melanjutkan hasil tertentu, misalnya `--from 20261227_101500_buat-submission` |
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
| `notebook.ipynb` | Notebook berisi data, grafik, skrip, skor tiap model, dan submission |
| `notebook_kaggle.ipynb` | Notebook yang sama, bisa langsung dijalankan di Kaggle tanpa repo |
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

## Notebook

Setiap permintaan yang berhasil di semua data juga menghasilkan `notebook.ipynb`:

1. Ringkasan data latih: tipe, nilai kosong, dan contoh tiap kolom.
2. Sebaran target dan fitur yang paling berhubungan dengannya.
3. Skrip `/code` beserta keluarannya.
4. Skor validasi setiap model dan setiap fold.
5. Submission dan sebaran prediksinya dibanding data latih.

Grafiknya sudah terisi saat dibuka. Model tidak dilatih dua kali: keluaran di bagian skrip berasal dari
pelatihan yang membuat `submission.csv`. **Run All** melatih ulang dan menulis hasilnya ke `hasil_notebook`,
jadi file asli tidak ditimpa. Kalau ada `--timeout` di permintaan, batas itu tidak berlaku di notebook.

```powershell
.\.venv\Scripts\python.exe -m jupyterlab artifacts\code\NAMA_FOLDER\notebook.ipynb
```

Untuk hasil lama yang belum punya notebook, atau setelah kamu mengubah `script.py` dan menjalankannya ulang:

```powershell
.\.venv\Scripts\python.exe -m src.code_assistant.notebook artifacts\code\NAMA_FOLDER
```

* `notebook.ipynb` membutuhkan repo ini dan file data di tempat aslinya. Untuk Kaggle, pakai `notebook_kaggle.ipynb`.
* Contoh nilai dari data ikut tersimpan di dalamnya. Cek aturan lomba sebelum membagikannya.
* Notebook yang sudah ada akan ditimpa kalau dibuat lagi. Simpan dengan nama lain kalau sudah kamu ubah.
* `--sample-only` tidak menghasilkan notebook.

### Menjalankannya di Kaggle

`notebook_kaggle.ipynb` dibuat bersama `notebook.ipynb`. Isinya sama, ditambah salinan modul repo yang dipakai skrip,
jadi tidak membutuhkan repo atau internet.

1. Di Kaggle, buat notebook baru, lalu pilih **File > Import Notebook** dan unggah `notebook_kaggle.ipynb`.
2. Pilih **Add Input** dan tambahkan data lombanya.
3. Pilih **Run All**. `submission.csv` ditulis ke `/kaggle/working`.

* Data dicari di `/kaggle/input` dari **nama filenya** (`train.csv`, `test.csv`, dan seterusnya, juga dalam `.zip`).
  Kalau namanya berbeda dengan yang di laptop, ubah `FILES` di sel Persiapan. Kalau nama yang sama ada di beberapa
  folder, isi `FOLDER_DATA`.
* Notebook ini belum berisi keluaran. Isi data, permintaanmu, dan lokasi file di laptop tidak ikut tersimpan.
* Versi library di Kaggle bisa berbeda dengan di laptop, jadi skornya bisa sedikit berbeda. `result.improve` dibatasi
  waktu, jadi hasilnya juga bergantung pada kecepatan komputer.
* Skrip tetap tulisan model bahasa lokal. Cek aturan lomba soal kode buatan AI sebelum membagikan notebooknya.

## Fungsi yang dipakai skrip

Semua ada di `src/code_assistant/kit.py`:

| Fungsi | Modul di baliknya |
|---|---|
| `kit.load` | Membaca `train`, `test`, atau `sample_submission` |
| `kit.cross_validate` | `src/dataset` (pemeriksaan kesiapan), `src/cleaning`, `src/training`, `src/evaluation` |
| `selection=` | `src/code_assistant/selection.py`: memilih fitur selangkah demi selangkah |
| `result.improve` | `src/code_assistant/improve.py`: menyetel dan menggabungkan model terbaik |
| Tanggal, teks, urutan waktu | `src/code_assistant/columns.py` |
| Rata-rata beberapa seed | `src/code_assistant/seeds.py` |
| Ambang keputusan | `src/code_assistant/cutoff.py` |
| Tabel tambahan | `src/code_assistant/tables.py`, dan `asof.py` untuk ringkasan sebelum suatu tanggal |
| Target encoding | `src/code_assistant/encoding.py` |
| Nilai dari waktu sebelumnya | `src/code_assistant/lags.py` |
| `kit.save_submission`, `kit.save_table` | `src/submission`, ditambah pemeriksaan ID, jumlah baris, dan nilai kosong |

## Melanjutkan hasil sebelumnya

```
/code lanjutkan, tambah fitur rasio harga dan luas
/code --from NAMA_FOLDER pakai metrik mae
```

Model menerima skrip terakhir yang berhasil beserta hasilnya, lalu mengubah bagian yang diminta.
File data, target, dan kolom ID ikut dipakai lagi; tulis opsinya kalau mau mengganti.
Skrip yang kamu ubah sendiri di folder itu juga ikut terbaca, tetapi jalankan ulang dulu
supaya skor lamanya cocok. Hasil lama tidak ditimpa, karena setiap permintaan punya folder baru.

Di akhir, skor lama dan baru dibandingkan di fold yang sama:

* **Lebih baik** atau **lebih buruk**: rata-rata bedanya lebih besar dari galat bakunya.
* **Bedanya terlalu kecil**: bisa jadi hanya kebetulan.
* **Tidak setara**: baris atau pembagian validasinya berubah, jadi angkanya jangan dibandingkan.

Percobaan yang gagal dilewati. Kalau hasil terakhir hanya dari `--sample-only`, skornya tidak dibandingkan.

## Beberapa tabel sekaligus

Kalau data lomba terbagi di beberapa file, tambahkan file lainnya dengan `--table`:

```
/code --train pelanggan_train.csv --test pelanggan_test.csv --table transaksi.csv --table produk.csv --target berhenti Buat submission dengan macro_f1
```

Kolom kuncinya dicari otomatis, dan hasilnya ditulis sebagai `[catatan]`:

```
[catatan] Tabel 'transaksi' disambungkan ke train/test lewat id_pelanggan (banyak baris per kunci, diringkas per kunci)
[catatan] Tabel 'produk' disambungkan ke transaksi lewat id_produk (satu baris per kunci, kolomnya ditambahkan)
```

| Bentuk tabel | Yang ditambahkan ke train dan test |
|---|---|
| Satu baris per kunci, misalnya produk, toko, atau cuaca per tanggal | Kolomnya langsung, misalnya `toko__luas` |
| Banyak baris per kunci, misalnya transaksi per pelanggan | Ringkasannya, misalnya `transaksi__baris` dan `transaksi__jumlah__rerata` |

Ringkasannya untuk angka: rata-rata, jumlah, terkecil, terbesar, sebaran, dan nilai terakhir kalau ada tanggalnya. Untuk
kategori: banyaknya nilai berbeda, nilai tersering, dan bagian dari lima nilai terbanyak. Untuk tanggal: hari pertama, hari
terakhir, dan rentangnya.

* **Baca catatannya.** Kalau kuncinya salah, sebutkan sendiri: `--key transaksi=id_pelanggan`, atau
  `--key transaksi=id:id_pelanggan` kalau namanya berbeda (kolom di train, lalu kolom di tabel itu). Dua kolom kunci
  ditulis `--key cuaca=toko,tanggal`.
* **Pasangan train dan test.** `transaksi_train.csv` dan `transaksi_test.csv` dikenali sebagai satu tabel `transaksi`. Begitu
  juga file bernama sama di folder `train` dan `test`.
* Kolom yang namanya sama dengan target tidak ikut dari tabel tambahan.
* Tabel tambahan dibaca utuh ke RAM. Untuk tabel puluhan juta baris, pakai `/task`, yang memakai SQL.

### Supaya masa depan tidak bocor

Pelanggan yang berhenti di bulan Maret tidak boleh dijelaskan oleh transaksinya di bulan Mei. Kalau train punya kolom tanggal
dan tabel tambahannya juga, `/code` meringkas **hanya baris yang tanggalnya sebelum tanggal di baris train itu**:

```
[catatan] Tabel 'transaksi' disambungkan ke train/test lewat id_pelanggan (banyak baris per kunci, diringkas dari baris yang 'waktu'-nya sebelum 'tanggal_pesan')
[catatan] 50% baris 'transaksi' tanggalnya tidak sebelum 'tanggal_pesan' di train dan tidak dipakai, supaya masa depan tidak bocor ke skor (--until transaksi=semua untuk memakai semuanya)
```

| Keadaan data | Yang dilakukan |
|---|---|
| Ada baris sebelum dan sesudah tanggal train, dan di test baris sesudahnya jauh lebih sedikit atau tidak ada file test | Hanya baris sebelumnya |
| Baris sesudahnya juga ada untuk data test | Semua baris, dengan catatan |
| Hampir semua barisnya sesudah tanggal train, misalnya tanggal daftar | Semua baris, dengan catatan |
| Tabel tersambung lewat tabel lain yang barisnya banyak per kunci | Semua baris, dengan peringatan |

* **Pilih sendiri** kalau tebakannya salah: `--until transaksi=tanggal_pesan`, `--until transaksi=tanggal_pesan:waktu` (kolom di
  train, lalu kolom di tabel itu), atau `--until transaksi=semua`. Kolomnya boleh tanggal atau angka yang urut.
* Waktu yang sama tidak dihitung "sebelum". Kalau tabelnya hanya mencatat hari, transaksi di hari yang sama tidak dipakai.
* Baris tanpa tanggal tidak dipakai. Baris train tanpa tanggal mendapat ringkasan kosong.
* Tanggalnya menjadi jarak, misalnya `transaksi__waktu__hari_sejak_terakhir`.
* Kolom yang diisi belakangan, misalnya status akhir sebuah pesanan, tetap bisa membocorkan jawaban. Cek artinya sendiri.

Uji dengan data buatan: pelanggan yang pergi jarang membeli lagi sesudahnya, dan data test 30 hari setelah train. Nilainya ROC
AUC, rata-rata lima data:

| Ringkasan | Model | Skor validasi | Skor di test |
|---|---|---:|---:|
| Semua baris | Logistic regression | 0,662 | 0,609 |
| Semua baris | LightGBM | 0,661 | 0,580 |
| Hanya sebelumnya | Logistic regression | 0,621 | 0,665 |
| Hanya sebelumnya | LightGBM | 0,598 | 0,612 |

Skor validasinya turun, tetapi skor test-nya naik. Kalau baris sesudahnya tidak membocorkan jawaban, hasil di test bisa sama atau
sedikit lebih rendah daripada memakai semua baris, jadi `--until TABEL=semua` layak dicoba sebagai pembanding.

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

### Rata-rata beberapa seed

Model seperti LightGBM, CatBoost, dan random forest memakai angka acak, jadi hasilnya sedikit bergantung pada keberuntungan.
Setelah penyetelan, model terbaik dilatih lagi dengan seed lain sampai 5 kali dan prediksinya dirata-rata:

```
Rata-rata 5 seed: rmse 3.3484 menjadi 3.3237. Model terakhir juga dilatih 5 kali
```

* Di tabel skor namanya berakhiran `+seed`. Dipakai kalau skornya naik; kalau tidak, model satu seed tetap dipakai.
* Seperempat waktu `minutes` disisihkan untuk ini. Kalau waktunya kurang, seed-nya lebih sedikit atau langkah ini dilewati.
* Model tanpa angka acak, seperti ridge, tidak diulang.
* `result.fit()` ikut melatih 5 kali, jadi lebih lama. Untuk mematikannya, sebutkan "tanpa rata-rata seed" di permintaan
  (`seeds=1`).

Kenaikannya kecil, tetapi selalu ada di uji pada data buatan. Nilai di 8.000 baris baru, rata-rata tiga data, 1 lalu 5 seed:

| Baris latih | Model | RMSE | ROC AUC |
|---:|---|---:|---:|
| 600 | CatBoost | 3,348 lalu 3,324 | 0,860 lalu 0,863 |
| 600 | LightGBM | 3,444 lalu 3,417 | 0,848 lalu 0,851 |
| 600 | Random forest | 3,637 lalu 3,630 | 0,854 lalu 0,856 |
| 4.000 | CatBoost | 3,079 lalu 3,067 | 0,874 lalu 0,876 |
| 4.000 | LightGBM | 3,145 lalu 3,134 | 0,862 lalu 0,864 |
| 4.000 | Random forest | 3,340 lalu 3,333 | 0,865 lalu 0,867 |

### Batas waktu dan catatan

* Waktunya paling banyak separuh sisa `--timeout`; sisanya untuk melatih di semua data.
  Pelatihan yang sedang berjalan diselesaikan dulu, jadi waktunya bisa lewat sedikit.
* Di percobaan sampel hanya 3 setelan yang dicoba, untuk memastikan skripnya jalan.
* Karena dibatasi waktu, laptop yang lebih cepat bisa mendapat setelan yang berbeda.
* Model buatan sendiri (dictionary) ikut digabung, tetapi setelannya tidak dicari.

## Ambang keputusan untuk F1

Biasanya kelas dengan peluang tertinggi yang dipilih, jadi untuk dua kelas ambangnya 0,50. Untuk metrik `f1`, `macro_f1`, dan
`weighted_f1` itu sering bukan yang terbaik, apalagi kalau satu kelas jarang. `/code` mencari ambang yang lebih baik secara
otomatis untuk model terbaik, dan sekali lagi setelah penyetelan:

```
Ambang keputusan lightgbm: 'ya' dipilih mulai peluang 0.30, bukan 0.50. macro_f1 0.6706 menjadi 0.7031
```

* Di tabel skor namanya `lightgbm+ambang`. Dipakai hanya kalau rata-rata kenaikannya lebih besar dari galat bakunya antar fold.
* Skor setiap fold memakai ambang yang dipelajari dari fold lain, jadi tidak dipercantik.
* Untuk tiga kelas atau lebih, peluang setiap kelas dikalikan sebuah angka, lalu yang terbesar dipilih.
* `predict_proba` tidak berubah. Metrik lain seperti accuracy dan ROC AUC tetap memakai cara biasa.
* `result.fit("lightgbm")` melatih model yang sama tanpa ambang baru.

Uji pada data buatan dengan 3.000 baris latih dan 6.000 baris baru yang tidak pernah dilihat, macro F1 rata-rata tiga data:

| Data | Cara biasa | Dengan ambang |
|---|---:|---:|
| Dua kelas, tidak seimbang | 0,698 | 0,732 |
| Empat kelas, tidak seimbang | 0,558 | 0,595 |
| Dua kelas, seimbang | 0,864 | 0,864 (tidak dipakai) |

## Validasi menurut waktu

Untuk lomba yang menebak masa depan, setiap fold dilatih dengan data lama dan dinilai di data sesudahnya.
Ini dipakai otomatis kalau semua tanggal di `--test` sesudah tanggal di `--train`, dan ditulis sebagai `[catatan]`.
Kalau tidak ada file test, sebutkan di permintaan: "validasi menurut waktu dengan kolom tanggal".

* Skornya biasanya lebih buruk daripada pembagian acak, tetapi lebih dekat dengan skor sebenarnya.
* Kolom waktu tidak boleh kosong. Fold awal yang kelasnya belum lengkap dilewati.
* Tidak bisa digabung dengan `group_column`. `time_column=False` mengembalikan pembagian acak.

### Fitur dari waktu sebelumnya

Kalau semua tanggal di `--test` sesudah `--train`, fitur dari target di masa lalu dibuat otomatis:

| Fitur | Isinya |
|---|---|
| `lalu__terakhir` | Nilai terakhir yang sudah diketahui |
| `lalu__14_hari_lalu`, `lalu__364_hari_lalu` | Nilai di hari yang sama beberapa minggu atau setahun sebelumnya |
| `lalu__rerata_musim` | Rata-rata empat hari yang sama terakhir, misalnya empat Senin |
| `lalu__rerata_7_hari`, `lalu__sebaran_28_hari` | Rata-rata bergerak dan naik turunnya |
| `lalu__rerata_semua` | Rata-rata sejak awal data |

Data per jam, minggu, atau bulan memakai satuannya sendiri. Kolom waktu berupa angka tidak punya fitur musiman.

* **Tanpa kebocoran.** Kalau test mencakup 14 hari ke depan, hanya nilai yang umurnya minimal 14 hari yang dipakai, juga di
  data latih dan validasi. Hari terakhir di test memang tidak bisa tahu nilai kemarin.
* **Banyak deret.** Kalau ada beberapa baris per tanggal, misalnya per toko dan barang, kolom pembedanya dicari otomatis dan
  ditulis di `[catatan]`. Kalau salah, sebutkan di permintaan: "deret per toko dan barang" (`lags=["toko", "barang"]`).
* **Dibandingkan dulu.** Setiap model juga diuji tanpa fitur ini (`ridge+tanpa_lag`), dan yang skornya terbaik dipakai.
  Karena itu pelatihannya kira-kira dua kali lebih lama. `lags=False` mematikannya.
* Tanpa file test, sebutkan jangkauannya: "tebak 7 hari ke depan, pakai nilai sebelumnya" (`lags=True, horizon=7`).
* Hanya untuk target angka atau dua kelas, dan paling banyak 30 juta sel (jumlah waktu dikali jumlah deret).

RMSE di periode akhir yang disembunyikan dari pelatihan (`ridge`, `lightgbm`, dan `extra_trees`; data publik):

| Data | Jangkauan | Tanpa | Dengan |
|---|---|---|---|
| Penjualan obat per bulan | 12 bulan | 5,33 | 2,47 |
| Penumpang pesawat per bulan | 24 bulan | 75,7 | 14,7 |
| Suhu minimum per hari | 90 hari | 3,29 | 2,79 |
| Suhu minimum per hari | 14 hari | 1,95 | 1,79 |
| 20 deret per jam (tanpa `extra_trees`) | 48 jam | 2089 | 2089 (fitur ini tidak dipilih) |

## Beda data train dan test

Skor validasi hanya bisa dipercaya kalau data test mirip data train. Setelah model dilatih dan sebelum submission ditulis,
fitur keduanya dibandingkan otomatis, tanpa memakai jawaban:

```
[catatan] Data test sangat berbeda dari data train (AUC 0.88, 0.50 = tidak bisa dibedakan), jadi skor leaderboard bisa jauh dari skor validasi
  b: kosong 0% di train, 58% di test
  kota: 'Surabaya' 0% di train, 42% di test
```

| AUC | Artinya |
|---|---|
| Sekitar 0,50 | Model kecil tidak bisa membedakan baris train dan test. Datanya mirip |
| Di atas 0,60 | Berbeda. Skor leaderboard bisa jauh dari skor validasi |
| Di atas 0,80 | Sangat berbeda. Cek dulu kolom yang disebut |

* Kolom yang disebut bisa dicoba tanpa dipakai: `/code lanjutkan, jangan pakai kolom kota`. Kalau skor validasinya hampir
  sama, lebih aman tidak memakainya. Kalau skornya turun jauh, kolom itu penting, jadi pertimbangkan dulu.
* **Mirip bukan jaminan.** Di data kecil, skor leaderboard tetap bisa lebih rendah karena kebetulan, atau karena fitur dan
  model dipilih dari skor validasi yang sama.
* Kolom tanggal dan nilai dari waktu sebelumnya tidak dibandingkan, karena memang berbeda di lomba yang menebak masa depan.
* Paling banyak 10.000 baris per tabel yang dipakai, jadi hanya butuh beberapa detik. Tabel di bawah 100 baris dan percobaan
  di sampel tidak diperiksa.
* Angkanya juga disimpan di `validation_summary.json`, bagian `train_and_test`.

## Kategori dengan banyak nilai (target encoding)

Kolom seperti kota, merek, atau ID toko biasanya diubah menjadi satu kolom 0/1 per nilai. Kalau nilainya ratusan, setiap
kolom hanya berisi sedikit baris dan model sulit belajar darinya. Target encoding menggantinya dengan satu angka: rata-rata
jawaban untuk nilai itu, misalnya rata-rata harga rumah di kota tersebut.

Ini dicoba otomatis kalau ada kolom kategori dengan lebih dari 20 nilai berbeda. Setiap model diuji dua kali, dengan cara
biasa (`lightgbm`) dan dengan target encoding (`lightgbm+target_encoding`), dan yang skornya terbaik dipakai.

* **Tanpa kebocoran.** Angkanya dipelajari di dalam setiap fold, dan sebuah baris latih tidak pernah ikut menghitung angkanya
  sendiri. Dengan `group_column`, baris satu grup juga tidak saling memberi tahu.
* Nilai yang barisnya sedikit ditarik ke rata-rata umum. Nilai baru di test mendapat rata-rata umum itu.
* Pelatihannya kira-kira dua kali lebih lama. Minta "tanpa target encoding" (`target_encoding=False`) untuk mematikannya.
* Minta "target encoding untuk kolom kota" (`target_encoding=["kota"]`) untuk memilih kolomnya sendiri.

Skor 5 fold pada data penerbangan publik, dengan kolom tujuan (sekitar 100 nilai) dan nomor pesawat (ribuan nilai).
Yang ditulis adalah model terbaik dari setiap cara:

| Yang ditebak | Baris | Metrik | Cara biasa | Target encoding |
|---|---:|---|---:|---:|
| Lama terbang | 12.000 | RMSE (lebih kecil lebih baik) | 11,01 | 10,11 |
| Maskapai, 5 kelas | 8.000 | Macro F1 | 0,894 | 0,973 |
| Terlambat atau tidak | 12.000 | ROC AUC | 0,714 | 0,706 (tidak dipilih) |

## Kolom tanggal dan teks

| Kolom | Menjadi |
|---|---|
| Tanggal (`2024-12-31`, `31/12/2024`, `2024-12`) | Hari keberapa, bulan, tanggal, hari dalam minggu, hari dalam tahun, jam |
| Teks bebas (rata-rata minimal 30 huruf dan 3 kata) | Jumlah huruf, jumlah kata, dan paling banyak 64 angka TF-IDF yang dipelajari di dalam fold |

Tanggal seperti `03/04/2024` dibaca hari dulu, kecuali data latih menunjukkan bulan dulu.
Teks pendek yang hampir selalu berbeda, misalnya nama orang, dilewati. Minta "pakai kolom judul" kalau perlu.
Untuk lomba yang isinya hanya teks, model bahasa di `src.nlp.fold_finetune` layak dicoba juga.

## Seleksi fitur (stepwise)

Sebutkan di permintaan, misalnya "pakai stepwise", "forward selection", atau "bandingkan forward dan backward":

```
/code --train train.csv --test test.csv --sample-submission sample_submission.csv --target SalePrice Pakai stepwise, metrik rmsle, lalu buat submission
```

| Cara | Langkahnya |
|---|---|
| `forward` | Mulai dari satu fitur, lalu menambah fitur yang paling menurunkan error |
| `backward` | Mulai dari semua fitur, lalu membuang fitur yang paling tidak berguna |
| `stepwise` | Seperti forward, tetapi fitur yang sudah masuk boleh dibuang lagi |

* Pemilihan diulang di dalam setiap fold dan hanya memakai data latih fold itu, jadi skornya tidak bocor.
* Setiap model diuji dua kali: dengan semua fitur (`ridge`) dan dengan fitur terpilih (`ridge+stepwise`). Yang skornya
  terbaik dipakai untuk submission, dan keluarannya menyebut apakah bedanya lebih dari kebetulan.
* Daftar fitur dipilih dari semua data latih. Angka seperti `4/5` berarti fitur itu terpilih di 4 dari 5 fold; angka kecil
  berarti pilihannya tidak stabil.
* Satu kolom kategori dipilih atau dibuang utuh, bukan per nilai.
* Fitur dinilai dengan regresi linear (ridge) karena cepat. Fitur yang hanya berguna lewat pola lengkung atau gabungan
  dengan fitur lain bisa terbuang. Untuk model pohon seperti LightGBM, semua fitur sering lebih baik.
* Tabel yang sangat lebar mulai dari 200 fitur terbaik, dan data besar memakai 50.000 baris untuk memilih.
* Kalau permintaan menyebut seleksi fitur tetapi skrip model tidak memakainya, skrip ditolak dan model memperbaikinya.

## Skor dari log target

Untuk lomba yang menilai RMSE dari log harga, misalnya prediksi harga rumah, minta "metrik rmsle":

```
/code --train train.csv --test test.csv --sample-submission sample_submission.csv --target SalePrice Buat submission dengan metrik rmsle
```

Model dilatih pada log(1 + target), dan prediksinya otomatis kembali ke skala asli.
Submission yang masih dalam skala log ditolak.

## Kolom yang tidak dipakai

Kolom yang tidak ada di data test, kolom jawaban asli, dan kolom angka yang urutannya sama
persis dengan target juga dilewati, karena membocorkan jawaban.

Kolom ID, kode yang hampir semua nilainya berbeda, kolom yang isinya satu nilai, dan kolom yang namanya
mirip jawaban tidak dipakai sebagai fitur. Baris kembar, pencilan, dan kelas tidak
seimbang tetap dipakai. Semuanya ditulis sebagai `[catatan]`, jadi baca bagian itu.

## Batasan

* Hanya data tabel. Untuk tabel yang sangat besar atau hubungan yang rumit pakai `/task`, untuk grafik pakai `/eda`.
* "Berhasil" berarti skrip jalan tanpa error, bukan berarti isinya benar. Baca skripnya.
* Tanpa penyetelan, model terbaik dipilih dari validasi silang yang sama, jadi skornya cenderung sedikit terlalu tinggi.
* Pemeriksaan skrip mencegah kesalahan model. Ini bukan pengaman terhadap kode yang sengaja dibuat jahat.
* Cek aturan lomba soal kode buatan AI sebelum submit.
