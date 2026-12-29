# Tampilan terminal

Tampilan satu layar penuh bergaya OpenCode: chat di kiri, graph di kanan. Chat di sini memakai mesin yang sama dengan [halaman chat web](CHAT.md), jadi jawaban, perintah, dan konfirmasinya sama. Halaman web tidak berubah dan tetap bisa dipakai.

Desainnya terinspirasi dari [OpenCode](https://github.com/anomalyco/opencode) (lisensi MIT). Kodenya ditulis sendiri dengan Python dan Textual, tanpa menyalin kode OpenCode. Proyek ini tidak berafiliasi dengan OpenCode.

## Memilih tampilan

```powershell
.\.venv\Scripts\python.exe -m src.main                          # menu pilihan
.\.venv\Scripts\python.exe -m src.main terminal                 # tampilan ini
.\.venv\Scripts\python.exe -m src.main terminal --root "D:\data" # boleh membaca folder lain juga
.\.venv\Scripts\python.exe -m src.main web --root "D:\data"     # halaman chat di browser
.\.venv\Scripts\python.exe -m src.main klasik                   # terminal baris biasa
```

Pilihannya sama dengan web: `--root`, `--data`, `--models`, `--runs`, `--registry`, `--graph`, `--vault`, `--no-agent`, dan `--no-run`.

Paket yang dibutuhkan adalah `textual` (sudah ada di `requirements.txt`).
Kalau masukan program berasal dari pipe, misalnya saat halaman web menjalankan perintah, yang dipakai selalu terminal klasik.

## Model berganti sendiri

Model dimuat di LM Studio sesuai isi pesan, dan model sebelumnya dibongkar. Nama modelnya diatur di `config/models.json`.

| Pesan | Model |
|---|---|
| Teks biasa dalam mode Agent (awal, sama seperti web) | Profil `agent` (Gemma), bisa membaca folder yang diizinkan |
| Teks biasa dalam mode Kode (Tab) | Profil `code` (OmniCoder), untuk menulis kode, tanpa membaca folder |
| Pesan yang berisi jalur gambar, dan `/classify` | Profil `vision` (Qwen3-VL) |

Mode Kode hanya ada di terminal. Baris `[model]` muncul di percakapan ketika model berganti.
Pergantian otomatis mengikuti `auto_switch` di `config/models.json`.

## Perintah dan konfirmasi

Ketik `/` untuk melihat semua perintah, termasuk `/konteks`, `/catatan`, `/classify`, `/relabel`, `/sortir`, `/notebook`, `/jupyter`, `/pip`, dan `/aktivitas`.

* Perintah yang menulis file atau berjalan lama menampilkan kartu dulu. Tekan Enter saat kotak pesan kosong untuk menjalankan, atau Esc untuk membatalkan. Tombolnya juga bisa diklik.
* Perintah itu berjalan di latar belakang dengan keluaran langsung di kartunya, jadi chat tetap bisa dipakai. Esc menghentikan yang terbaru.
* Klik baris hasil `/ls` dan `/find` untuk membuka folder atau file.
* Gambar tampil sebagai pratinjau kotak-kotak warna. Model tetap menerima gambar aslinya.
* Konteks tersemat dan catatan aktivitas dipakai bersama dengan web. Riwayat percakapan tidak: masing-masing punya sendiri.

## Tombol

| Tombol | Fungsi |
|---|---|
| Enter | Kirim; saat kosong, jalankan kartu yang menunggu |
| Ctrl+J | Baris baru |
| Tab | Ganti mode Agent (membaca folder) atau Kode (OmniCoder) |
| `/` atau Ctrl+P | Daftar perintah; panah untuk memilih, Tab atau Enter untuk mengisi |
| Esc | Batalkan kartu, hentikan jawaban, atau hentikan perintah yang berjalan |
| Panah atas dan bawah | Pesan sebelumnya |
| PageUp, PageDown | Gulir percakapan |
| Ctrl+G | Tampilkan atau sembunyikan graph |
| Ctrl+panah atas, Ctrl+panah bawah | Perbesar atau perkecil graph |
| Ctrl+Home | Kembalikan graph ke ukuran semula |
| Ctrl+N atau `/clear` | Percakapan baru; konteks tersemat tetap dipakai |
| Ctrl+C | Salin teks yang diblok; kalau tidak ada, kosongkan pesan, hentikan jawaban, lalu keluar (dua kali bila masih ada perintah berjalan) |
| `/quit` | Perbarui vault, lalu keluar |

`/ask` dan `/agent` tanpa teks hanya mengganti mode.

## Graph

Graph terisi sendiri setiap kali Anda mengirim pesan. Tidak perlu perintah apa pun.

| Titik | Muncul ketika |
|---|---|
| Agent, kode, perintah | Anda mengirim pesan. Pesan dihubungkan ke pesan sebelumnya |
| File | Jalur file ditulis di pesan, atau file yang benar-benar ada disebut di hasilnya (paling banyak 5 per hasil) |
| Tool | Agent memakai tool itu |
| Topik | Kata yang sama muncul di dua pesan atau lebih |

Dua pesan yang memakai file, tool, atau topik yang sama terhubung lewat titik itu. Klik titik untuk melihat isinya; klik titik pesan juga menggulir percakapan ke sana.

### Melanjutkan pekerjaan sebelumnya

Graph disimpan otomatis. Graph lama dibuka lagi, dan pesan baru ditambahkan di sana, dalam dua keadaan:

* `/code lanjutkan ...` atau `/code --from FOLDER ...` membuka graph dari pekerjaan `/code` yang dilanjutkan, juga setelah program ditutup. Pesannya terhubung langsung ke pekerjaan itu, bukan ke obrolan sebelumnya. Hasil `/code` yang belum ada di graph mana pun, misalnya dari halaman web, ikut ditambahkan.
* Pesan pertama setelah program dibuka menyebut file yang sudah ada di graph lama. Kalau ada beberapa, yang terbaru dipakai.

Selain itu graph dimulai dari kosong. `/clear` juga memulai graph baru; yang lama tetap tersimpan.
Yang kembali hanya graph, bukan percakapan di sebelah kiri, dan model tidak mengingat obrolan dari sesi sebelumnya.

Simpanannya di `artifacts\terminal_graphs` di komputer Anda dan tidak masuk Git. Isinya teks pesan Anda, jalur file, dan nama tool, tanpa jawaban model dan isi file. Hapus folder itu untuk menghapus semua graph lama.

Gulir roda mouse di atas graph untuk zoom (50% sampai 600%, berpusat di kursor), seret untuk menggeser, dan klik ganda untuk kembali.
Ukuran huruf tetap sama; zoom merenggangkan titik supaya nama yang berdesakan terbaca.

Batasnya:

* Satu graph memuat pesan pertama dan 24 pesan terakhir.
* Topik dicari dari kesamaan kata, bukan dari pemahaman model. Kata dengan arti sama tetapi tulisan berbeda tidak terhubung.
* Graph disembunyikan bila jendela lebih sempit dari 90 kolom.
* Ini terpisah dari graph Aktivitas di web dan dari graph pengetahuan (`/knowledge`).

## Cara kerja

`src/tui/app.py` menggambar layar. Mesin chat web (`src/ui/chat.py`) berjalan di proses lain (`src/tui/worker.py` dan `engine.py`), jadi pekerjaan lama bisa dihentikan dan keluaran pustaka tidak merusak layar.
Esc memutus permintaan ke LM Studio; kalau dalam 4 detik belum berhenti, prosesnya dimatikan dan dimulai ulang dengan riwayat chat yang sama. Keluar dari program juga menghentikan perintah yang masih berjalan.
