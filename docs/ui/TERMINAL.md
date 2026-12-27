# Tampilan terminal

Tampilan satu layar penuh bergaya OpenCode: chat di kiri, graph di kanan. Halaman web tidak berubah dan tetap bisa dipakai.

## Memilih tampilan

```powershell
.\.venv\Scripts\python.exe -m src.main                          # menu pilihan
.\.venv\Scripts\python.exe -m src.main terminal                 # tampilan ini
.\.venv\Scripts\python.exe -m src.main web --root "D:\data"     # halaman chat di browser
.\.venv\Scripts\python.exe -m src.main klasik                   # terminal baris biasa
```

Paket yang dibutuhkan adalah `textual` (sudah ada di `requirements.txt`).
Kalau masukan program berasal dari pipe, misalnya saat halaman web menjalankan perintah, yang dipakai selalu terminal klasik.

## Tombol

| Tombol | Fungsi |
|---|---|
| Enter | Kirim |
| Ctrl+J | Baris baru |
| Tab | Ganti mode Chat (model utama) atau Agent (dengan tool) |
| `/` atau Ctrl+P | Daftar perintah; panah untuk memilih, Tab atau Enter untuk mengisi |
| Esc | Hentikan yang sedang berjalan |
| Panah atas dan bawah | Pesan sebelumnya |
| PageUp, PageDown | Gulir percakapan |
| Ctrl+G | Tampilkan atau sembunyikan graph |
| Ctrl+panah atas, Ctrl+panah bawah | Perbesar atau perkecil graph |
| Ctrl+Home | Kembalikan graph ke ukuran semula |
| Ctrl+N atau `/new` | Sesi baru |
| Ctrl+C | Salin teks yang diblok; kalau tidak ada, kosongkan pesan, hentikan yang berjalan, lalu keluar |
| `/quit` | Perbarui vault, lalu keluar |

Semua perintah terminal klasik berlaku, karena program yang sama menjalankannya.
`/ask` dan `/agent` tanpa teks hanya mengganti mode. Perintah khusus halaman web, seperti `/konteks` dan `/classify`, tetap hanya ada di web.

## Graph

Graph terisi sendiri setiap kali Anda mengirim pesan. Tidak perlu perintah apa pun.

| Titik | Muncul ketika |
|---|---|
| Chat, agent, perintah | Anda mengirim pesan. Pesan dihubungkan ke pesan sebelumnya |
| File | Jalur file ditulis di pesan, atau file yang benar-benar ada disebut di hasilnya (paling banyak 5 per hasil) |
| Tool | Agent memakai tool itu |
| Topik | Kata yang sama muncul di dua pesan atau lebih |

Dua pesan yang memakai file, tool, atau topik yang sama terhubung lewat titik itu. Klik titik untuk melihat isinya; klik titik pesan juga menggulir percakapan ke sana.

Gulir roda mouse di atas graph untuk zoom (50% sampai 600%, berpusat di kursor), seret untuk menggeser, dan klik ganda untuk kembali.
Ukuran huruf tetap sama; zoom merenggangkan titik supaya nama yang berdesakan terbaca.

Batasnya:

* Graph memuat 25 pesan terakhir dari sesi ini, hanya di memori, dan hilang saat program ditutup.
* Topik dicari dari kesamaan kata, bukan dari pemahaman model. Kata dengan arti sama tetapi tulisan berbeda tidak terhubung.
* Graph disembunyikan bila jendela lebih sempit dari 90 kolom.
* Ini terpisah dari graph Aktivitas di web dan dari graph pengetahuan (`/knowledge`).

## Cara kerja

`src/tui/app.py` menggambar layar. Asisten berjalan di proses lain (`src/tui/worker.py`), jadi perintah yang lama bisa dihentikan dan keluaran pustaka tidak merusak layar.
Esc meminta perintah berhenti; kalau dalam 4 detik belum berhenti, prosesnya dimatikan dan dimulai ulang dengan riwayat chat yang sama.
