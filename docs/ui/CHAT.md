# Halaman chat (Phase 18.7 sampai 18.38)

Halaman chat di antarmuka web lokal: ketik `/` dan semua perintah muncul sebagai menu.

Keadaan per 2026-12-23: fase sampai 18.38 terpasang, dan 189 tes chat dan UI lulus (2 dilewati) di mesin pengguna.

```
python -m src.ui.chat --root "D:\data-saya"      # lalu buka http://127.0.0.1:8765/chat
```

| Perintah | Fungsi | Fase |
|---|---|---|
| `/ls` `/read` `/find` `/grep` `/roots` `/folder` | Melihat folder dan file yang diizinkan | 18.7, 18.24 |
| Perintah terminal, misalnya `/eda` atau `/vault` | Dijalankan setelah kartu konfirmasi | 18.8 |
| `/image`, atau jalur gambar di dalam pesan | Bertanya tentang gambar, bisa bersama dokumen | 18.9, 18.12 |
| `/konteks`, `/catatan` | Menyematkan file atau PDF sebagai konteks, dan menambah catatan | 18.19 sampai 18.25, 18.32 |
| `/classify` (`--audit`), `/relabel`, `/sortir` | Saran label gambar, tinjauan label, dan salin per label | 18.13 sampai 18.17, 18.29 |
| `/notebook`, `/jupyter`, `/pip` | Membuat dan menjalankan notebook, memasang paket | 18.14, 18.34 sampai 18.39 |
| `/aktivitas` | Riwayat pekerjaan penting | 18.27 |

Setiap perintah yang menulis file atau menjalankan program meminta konfirmasi dulu. Bagian di bawah adalah catatan per fase.
Bila catatan lama berbeda dengan yang baru, fase yang lebih baru yang berlaku.

# Phase 18.7 - Halaman chat pertama

## Menjalankan

```
python -m src.ui.chat                       # http://127.0.0.1:8765/chat
python -m src.ui.chat --root "D:\Obsidian\Vault" --root "D:\data"   # folder tambahan yang boleh dibaca
python -m src.ui.chat --no-agent            # hanya perintah /, tanpa model
```

Halaman lama (`/`, `/datasets`, `/runs`, ...) tetap ada di server yang sama. `python -m src.ui serve` tidak berubah.

## Apakah tampilan seperti Claude berarti tidak bisa membaca folder?

Bisa. Browser memang tidak boleh membaca folder komputer, tetapi server Python ini berjalan di PC Anda sendiri
dan **server** yang membaca folder; browser hanya menampilkan hasilnya. Terminal tidak lebih mampu membaca folder
daripada halaman ini. Bedanya hanya tampilan, dan perintah yang menulis atau berjalan lama tetap lebih aman di terminal.

## Yang berjalan di halaman

| Perintah | Fungsi |
|---|---|
| `/help` `/status` `/roots` | bantuan, status, folder yang diizinkan |
| `/ls [FOLDER]` | isi folder (klik baris untuk membuka folder atau file) |
| `/read FILE [--lines 1-80]` | baca file teks |
| `/find BAGIAN_NAMA [FOLDER]` | cari file menurut nama |
| `/grep TEKS [FOLDER_ATAU_FILE]` | cari teks di dalam file |
| `/ui status` `/ui overview` | ringkasan Stage 18 |
| `/clear` | hapus percakapan dan riwayat agent |
| teks biasa | dijawab agent (model di `config/app.json`, LM Studio) dengan alat baca folder |

Semua perintah lain di `src/orchestrator/app.py` (mis. `/regression`, `/vault`, `/vision`) ikut tampil di menu dengan
label "terminal". Daftarnya dibaca dari teks `app.py` setiap kali menu dibuka, jadi perintah baru ikut muncul sendiri.
Memilihnya di halaman hanya menampilkan perintah yang harus diketik di terminal (`python -m src.main`).

## Pengaman

* Hanya baca. Tidak ada perintah menulis, memindah, menghapus atau menjalankan program di halaman ini.
* Hanya folder di `allowed_roots` (`config/chat.json`) dan `--root`. Jalur dibereskan dulu (`..`, symlink, junction), jalur di luar ditolak.
* Nama yang biasanya berisi rahasia ditolak dan tidak muncul di daftar: `.env`, `*.key`, `*.pem`, `id_rsa*`, `.git`, `.ssh`, `*secret*`, `*credential*`, dst. Tambah lewat `deny_names`.
* File biner tidak ditampilkan; teks dibatasi (200 KB, 400 baris per baca, 200 entri per folder).
* Server hanya di 127.0.0.1, memeriksa nama Host dan Origin, dan setiap permintaan yang membaca file atau memanggil model butuh token per-server (dibuat setiap server dimulai). Tidak ada sumber luar; skrip halaman memakai nonce.
* Agent punya alat baca yang sama (`list_folder`, `read_text_file`, `find_files`, `search_text`) dengan batas dan daftar tolak yang sama, ditambah alat UI baca-saja Phase 18.6. Isi file diperlakukan sebagai data, bukan perintah.
* Tidak ada login karena server hanya mendengar di 127.0.0.1. Riwayat chat hanya di memori dan hilang saat server berhenti.

## config/chat.json

```json
{
  "allowed_roots": ["."],
  "deny_names": [],
  "limits": {"max_read_lines": 400},
  "agent": true
}
```

`allowed_roots` boleh relatif terhadap folder proyek atau jalur lengkap (mis. vault Obsidian). Folder yang tidak ada dilewati.
Nilai `limits` yang dikenali: `max_read_bytes`, `max_read_lines`, `max_list_entries`, `max_find_results`, `max_grep_hits`,
`max_scan_files`, `max_grep_file_bytes`, `max_depth`.

## Batas Phase 18.7 (sebagian sudah diatasi fase berikutnya)

* Belum ada penulisan dari chat. (Sejak 18.13 ada, lewat kartu konfirmasi.)
* Perintah terminal belum bisa dijalankan dari halaman. (Sejak 18.8 bisa.)
* Tidak diuji dengan LM Studio sungguhan di lingkungan pembuatan; agent diuji dengan model tiruan. Coba `/status`, lalu satu teks biasa.
* Belum ada tautan "Chat" di menu halaman lama; buka `/chat` langsung. (Sejak 18.18 ada.)

## Phase 18.8 - Semua perintah berjalan dari chat

Perintah terminal (`/regression`, `/vault`, `/vision`, `/eda`, `/model-install`, dst.) sekarang bisa dijalankan dari halaman chat.

1. Ketik perintah seperti di terminal, misalnya `/vault sync`. Halaman menampilkan kartu konfirmasi dengan baris perintah lengkap.
2. Klik **Jalankan**. Server memulai `python -m src.main` (program yang sama dengan terminal, interpreter yang sama dengan server) di folder proyek, mengirim satu baris itu lalu `/quit`.
3. Keluaran tampil langsung di kartu, dengan status (berjalan, selesai, gagal, melewati batas waktu, dihentikan) dan kode keluar. Tombol **Hentikan** mematikan proses beserta anak prosesnya.

Pengaman: tidak ada shell dan halaman tidak menyusun baris perintah sendiri. Teks yang dijalankan harus satu baris, diawali nama perintah yang ada di `src/orchestrator/app.py`, dan tidak boleh berisi karakter kontrol. Server menyimpan teks persis yang Anda lihat di kartu; hanya teks itu yang bisa dimulai, sekali pakai, dalam 5 menit. Satu perintah pada satu waktu, dengan batas waktu (`run.timeout_seconds` di `config/chat.json`, bawaan 3600 detik). Keluaran hanya di memori. Setiap permintaan tetap butuh token server dan lolos pemeriksaan Host dan Origin.

Tidak bisa dijalankan dari halaman: `/ask /agent /agent-history /agent-reset /history /reset /quit` (hanya berarti di dalam satu sesi terminal). Di halaman, teks biasa sudah dijawab agent dan `/clear` memulai ulang. Perintah dengan mode multibaris (`/send`) tidak didukung; tulis dalam satu baris.

Catatan: perintah yang meminta masukan tambahan di tengah jalan tidak bisa menjawab, karena stdin sudah ditutup setelah `/quit` (program akan berhenti, bukan menggantung). Perintah yang menulis tetap menulis seperti di terminal, jadi baca kartu konfirmasi dengan teliti.

```json
{ "run": { "enabled": true, "timeout_seconds": 3600 } }
```

Matikan dengan `"enabled": false` di `config/chat.json` atau `python -m src.ui.chat --no-run`.

## Phase 18.9 - Baca gambar di chat

Chat bisa menjelaskan gambar. Agent teks (Gemma) tidak bisa melihat gambar, jadi chat memakai model vision terpisah di LM Studio (bawaan `qwen3-vl-8b-instruct`, sama dengan review label Stage 5). Model itu harus sudah dimuat di LM Studio.

Cara pakai (dua cara, hasilnya sama):

* `/image "D:\folder\gambar.jpg" apa isinya?`
* atau tulis biasa, sebut jalur file gambarnya: `bisakah kamu memberitahu aku gambar apakah ini? "D:\folder\gambar.jpg"`

Jawaban tampil dengan gambar kecil di atasnya. Format: jpg, jpeg, png, webp, bmp, gif (maks. 25 MB). Dengan Pillow, gambar diperkecil di memori (sisi terpanjang 1024 px) sebelum dikirim; tanpa Pillow, gambar sampai 4 MB dikirim apa adanya.

Gambar harus ada di folder yang diizinkan (`allowed_roots` di `config/chat.json` atau `--root`), karena aturan baca file yang sama berlaku. Contoh: `python -m src.ui.chat --root "D:\bebasajakatanya\DATASCAPE"`. Gambar tidak ditulis ke mana pun dan hanya dikirim ke alamat lokal; `vision.base_url` selain localhost ditolak.

Pengaturan opsional di `config/chat.json`:

```json
{ "vision": { "model": "qwen3-vl-8b-instruct", "max_image_side": 1024, "max_tokens": 700, "timeout_seconds": 180, "enabled": true } }
```

`base_url` bawaan diambil dari `llm.base_url` di `config/app.json`. Batas: satu gambar per pertanyaan dan tidak ada riwayat percakapan untuk gambar (pertanyaan lanjutan harus menyebut jalur lagi). Tidak diuji dengan model vision sungguhan di lingkungan pembuatan; diuji dengan server tiruan.

## Phase 18.10 - Waktu tunggu di chat

Setiap pesan yang menunggu jawaban menampilkan penghitung waktu yang berjalan tiap detik: "Menunggu jawaban... 7 detik". Setelah jawaban datang, waktu totalnya ditulis di bawah jawaban ("waktu: 12 detik").

Perintah yang dijalankan dari chat memakai format yang sama di judul kartunya, dan waktunya berhenti saat perintah selesai, gagal, dihentikan atau melewati batas waktu (diambil dari jam server, bukan dari browser).

Format: di bawah satu menit hanya detik ("45 detik"); mulai satu menit, detik tetap ikut ("2 menit 5 detik"); mulai satu jam, menit dan detik ikut ("1 jam 2 menit 5 detik"). Kartu konfirmasi tidak memakai waktu karena belum ada yang berjalan.

## Phase 18.11 - Ingatan gambar dan alat pengetahuan

Dua perbaikan agar chat nyambung:

1. **Jawaban gambar masuk ke riwayat agent.** Sebelumnya jawaban model vision tidak diketahui agent teks (Gemma), sehingga pertanyaan lanjutan seperti "gambar tadi termasuk kategori apa?" dijawab "belum ada gambar". Sekarang tiap jawaban gambar disimpan di riwayat agent sebagai pasangan pesan bertanda `[Jawaban model vision ...]` (maksimal 10 terakhir, dan dibatasi `agent.max_turns`). Agent tetap tidak bisa melihat gambar; ia hanya membaca jawaban tertulis tadi. `/clear` menghapus semuanya. Riwayat hanya di memori dan hilang bila server dimulai ulang.
2. **Alat pengetahuan Stage 16 dipasang ke agent**: `knowledge_status`, `knowledge_find`, `knowledge_lineage`, `knowledge_path`, `knowledge_vault_guard` (baca saja). Bila server dimulai dengan `--vault` atau `--graph`, jalur itu diberitahukan ke agent supaya ia tahu folder mana yang dipakai. Petunjuk agent juga diubah: untuk pertanyaan tentang dokumen atau catatan proyek, cari dulu dengan `find_files` dan `search_text`, lalu baca filenya, jangan menebak.

Jalankan misalnya: `python -m src.ui.chat --vault "D:\bebasajakatanya\Obsidian\Vaults\aica-artifacts" --graph "FOLDER_GRAF"`.

Batas yang jujur: agent tidak mencari di vault secara otomatis sebelum setiap jawaban; ia memakai alat bila model memutuskan perlu. Model kecil seperti `gemma-4-e2b` sering lalai memakai alat atau salah menafsirkan konteks. Bila hasilnya kurang, model agent di `config/app.json` yang diganti paling berpengaruh. Pengambilan konteks otomatis dari vault (retrieval sebelum menjawab) baru ada sejak 18.28.

## Phase 18.11.1 - Perbaikan server chat

Server chat kini selalu membaca isi permintaan POST sebelum menolaknya (token salah, Origin atau Host asing, tipe isi salah, terlalu besar). Sebelumnya, di Windows, koneksi yang ditutup dengan data belum terbaca di-reset sehingga klien tidak pernah menerima jawaban penolakan (`ConnectionAbortedError 10053` di `test_token_origin_host_and_type`). Penolakannya sendiri tidak berubah. Permintaan yang isinya lebih dari 16 KB tetap ditolak dengan 413 (isi yang dibaca dibatasi 1 MB).

## Phase 18.12 - Beberapa file dalam satu pesan

Satu pesan boleh memuat beberapa file sekaligus, misalnya dokumen konteks dan gambar:

`"D:\folder\DATASCAPE 2026.md" baca konteks ini dulu, lalu tentukan gambar ini termasuk kategori apa? "D:\folder\Semua_Gambar\Aman_00037.jpg"`

* Dokumen teks (`.md .txt .csv .tsv .json .yaml .yml .log .py`) dibaca dengan aturan baca file yang sama (folder yang diizinkan, daftar tolak) lalu diberikan ke model vision sebagai konteks tertulis. Isinya diperlakukan sebagai data, bukan perintah. Batas: 3 dokumen, 12.000 karakter per dokumen dan 20.000 karakter seluruhnya; bila terpotong, judul jawaban memberi tanda "(dipotong)".
* Gambar (`.jpg .jpeg .png .webp .bmp .gif`): sampai 4 gambar per pertanyaan, semuanya dikirim bersama sehingga bisa dibandingkan. Semua gambar tampil kecil di atas jawaban.
* Pesan yang hanya berisi dokumen, tanpa gambar, tetap dijawab agent teks seperti biasa.
* Satu file di luar folder yang diizinkan, di daftar tolak, atau lebih dari batas membuat seluruh pesan ditolak (tidak ada yang dikirim ke model).
* Riwayat agent mencatat nama gambar dan nama dokumen konteksnya, sehingga pertanyaan lanjutan tentang gambar tadi nyambung.

Batas: model vision hanya melihat teks konteks yang dilampirkan di pesan itu. Dokumen yang tidak disebut jalurnya tidak ikut dibaca.

## Phase 18.13 dan 18.14 - Klasifikasi batch dan Jupyter

### /classify (18.13)

`/classify "D:\...\DATASCAPE 2026.md" "D:\...\Semua_Gambar" --output "D:\...\hasil.csv" [--classes A1,B2,C3] [--limit N] [--resume]`

Memberi file konteks dan folder gambar, hasilnya CSV. Gambar tidak perlu berlabel di dalamnya; kode kelas dibaca dari file konteks.

1. Kartu konfirmasi menampilkan konteks, folder, jumlah gambar, **daftar kelas yang terbaca**, nama CSV, dan perkiraan waktu. Daftar kelas dicari model dari file konteks, atau diberikan lewat `--classes`. Periksa daftarnya; bila salah, batalkan lalu beri `--classes`. Tanpa `--output`, CSV dibuat sebagai file baru di samping folder gambar.
2. Setelah Jalankan, tiap gambar dikirim sendiri ke model vision dengan isi konteks sebagai aturan (data referensi, bukan perintah). Jawaban harus berupa salah satu kelas. Selain itu hasilnya `tidak_pasti` dengan label kosong, tidak dipaksa menjadi kelas.
3. Kartu menampilkan kemajuan, jumlah per kelas, waktu berjalan dan tombol Hentikan. Baris CSV ditulis satu per satu, jadi pekerjaan yang terhenti tetap tersimpan. Lanjutkan dengan perintah yang sama ditambah `--resume`.
4. Kolom CSV: `image,label,confidence,reason,status`. status: `ok`, `tidak_pasti`, atau `galat` (permintaan ke model gagal untuk gambar itu). Tiga galat beruntun menghentikan pekerjaan. `reason` yang diawali `= + - @` diberi spasi di depan agar tidak dibaca Excel sebagai rumus.

Pengaman: CSV hanya dibuat di folder yang diizinkan sebagai file baru (file yang sudah ada ditolak, kecuali `--resume` pada CSV buatan perintah ini), gambar hanya dibaca, dan satu klasifikasi berjalan pada satu waktu. Batas 20.000 gambar per folder (tidak rekursif).

Yang perlu diingat: hasilnya adalah saran model, bukan label pasti. Waktunya sekitar 9 detik per gambar pada Qwen3-VL 8B (1.000 gambar kira-kira 2,5 jam). Akurasinya belum diukur; uji dulu dengan `--limit 20` dan periksa sendiri. Format kolom untuk submission kompetisi (misalnya `id,label`) tidak ditebak; ubah CSV sesuai format kompetisi setelahnya.

### /jupyter (18.14)

* `/jupyter open NOTEBOOK.ipynb`: setelah konfirmasi, menjalankan `python -m jupyterlab` di 127.0.0.1 dengan token acak, dengan folder akar (salah satu folder yang diizinkan, tempat notebook berada). Kartu menampilkan tautan "Buka Jupyter Lab di tab baru". `/jupyter stop` atau tombol Hentikan mematikannya. `/jupyter status` menampilkan tautannya lagi.
* `/jupyter run NOTEBOOK.ipynb [--timeout DETIK]`: setelah konfirmasi, menjalankan semua sel dengan `jupyter nbconvert --execute` dan menyimpan hasilnya sebagai notebook baru `NAMA_executed_TANGGAL_JAM.ipynb` di folder yang sama. Notebook asli tidak diubah. Kernel `python3` dari Python yang menjalankan chat (ipykernel harus terpasang). Log dan waktunya tampil di chat.

Menjalankan notebook berarti menjalankan kodenya di komputer ini dengan izin Anda; kartu konfirmasi mengatakannya. Jupyter Lab membuka seluruh folder akar, bukan hanya satu notebook. Tidak ada yang dipasang otomatis: bila `jupyterlab` atau `nbconvert` belum ada, perintah menjelaskan `pip install` yang perlu Anda jalankan sendiri. Dengan `--no-run` atau `run.enabled=false` di `config/chat.json`, `/classify` dan `/jupyter` dimatikan.

Selain itu, pengecekan gambar kini memeriksa isi file (bukan hanya ekstensi), jadi file teks yang diberi nama `.png` ditolak walau Pillow tidak terpasang.

## Phase 18.15 - Perbaikan jawaban kosong model vision

Gejala: pesan berisi dokumen konteks dan gambar dijawab "the vision model returned an empty answer". Penyebab yang paling mungkin: teks konteks (sampai 12.000 karakter) plus token gambar melebihi Context Length model di LM Studio, sehingga model tidak menghasilkan teks. Perubahan:

* `vision.max_context_chars` (bawaan 6000, boleh 500-50000 di `config/chat.json`) membatasi total teks konteks yang dikirim bersama gambar. Dulu 12.000.
* Bila model tetap menjawab kosong dan ada dokumen konteks, chat mencoba sekali lagi otomatis dengan konteks sepertiganya. Judul jawaban diberi tanda "(dipotong otomatis karena model kehabisan ruang)".
* Pesan galat kini menyebut `finish_reason`, `prompt_tokens` dan `completion_tokens` dari LM Studio beserta petunjuknya: Context Length terlalu kecil, `max_tokens` habis (`vision.max_tokens`), atau model menghabiskan token untuk berpikir (pakai varian `-instruct`).
* `/classify` memakai batas konteks yang sama, jadi konteks yang panjang dipotong sebelum dikirim untuk setiap gambar. Kartu konfirmasi menandai bila konteks dipotong.

Yang tidak bisa diperbaiki dari sini: Context Length model diatur di LM Studio saat model dimuat (Load, lalu Context Length). Untuk konteks panjang dan gambar sekaligus, 8192 atau lebih disarankan.

## Phase 18.16 - Audit label data train

`/classify KONTEKS.md FOLDER_TRAIN --audit [--label-from auto|prefix|folder] [--classes A,B,C] [--limit N] [--output hasil.csv] [--resume]`

Untuk memeriksa apakah label di data TRAIN sudah sesuai dengan isi gambarnya. Mode ini hanya memberi saran untuk ditinjau manusia; ia tidak melabeli apa pun dan tidak mengubah file atau folder gambar.

* Label asli diambil dari awalan nama file (`Aman_00037.jpg` menjadi `Aman`) atau, bila gambar ada di subfolder per kelas, dari nama subfolder (`--label-from folder`). `auto` memilih subfolder bila ada, jika tidak awalan nama file. Label yang tidak termasuk daftar kelas ditandai `label_asli_tidak_dikenal`.
* Model menebak **tanpa diberi tahu label aslinya**, supaya tebakannya tidak condong ke label yang sudah ada. Hasilnya dibandingkan di kolom `match`: `sama`, `berbeda`, `tidak_pasti` (model tidak memberi kelas yang valid) atau `label_asli_tidak_dikenal`.
* Kolom CSV: `image,original_label,label,confidence,reason,status,match`. Gambar yang patut ditinjau adalah yang `match=berbeda` dengan `confidence` tinggi.
* Kartu kemajuan menampilkan jumlah per `match`, persentase kecocokan, dan pasangan beda terbanyak (misalnya `Rusak -> Aman: 12`).
* Folder yang jalurnya mengandung kata `test`, `tes`, `testing` atau `uji` ditolak sebelum satu gambar pun dibaca. Bila folder itu memang data train, tambahkan `--allow-test-folder`.
* Kartu konfirmasi mengingatkan agar aturan kompetisi dicek. Banyak kompetisi (termasuk DATASCAPE 2026) melarang VLM untuk inference atau prediksi pada data test dan mewajibkan AI Declaration untuk pemakaian sebagai alat bantu. Memakai hasil audit sebagai bahan tinjauan manual di data train tidak sama dengan memprediksi data test, tetapi keputusan akhirnya ada pada Anda dan panitia.

Batas: hasil audit hanya sebaik model visionnya. Model 8B bisa keliru pada gambar yang halus atau berderau. Jadikan hasilnya daftar kandidat untuk dilihat sendiri, jangan hapus atau ubah label otomatis. Coba dulu dengan `--limit 50` dan lihat apakah baris `berbeda` memang masuk akal.

### Merapikan gambar sebelum dilabeli (`--rapikan`)

Tambahkan `--rapikan` pada `/classify` (dengan atau tanpa `--audit`) untuk gambar yang berotasi, bertepi hitam, berbintik, terlalu gelap atau pucat, atau kecil. Salinan yang sudah diluruskan dan dibersihkan dikirim ke model; file asli tidak diubah. Gambar tanpa masalah itu dibiarkan.

Lihat dulu pengaruhnya pada 20 gambar acak:

`python -m src.vision.image_tidy --images "D:\...\Semua_Gambar" --output "D:\...\banding.jpg"`

Batas: gambar yang terbalik atau tercermin tidak dikenali, memperbesar tidak menambah detail, dan penghalusan bintik bisa menyamarkan kerusakan kecil. Bandingkan hasil audit dengan dan tanpa `--rapikan` pada gambar yang sama sebelum memakainya untuk semua.

## Phase 18.17 - Relabel dengan keputusan Anda

Mengubah hasil audit (`/classify --audit`) menjadi file label baru tanpa menyentuh gambar maupun label asli. VLM hanya memberi saran; yang mengubah label adalah keputusan Anda, baris demi baris.

1. `/relabel make "D:\...\hasil_audit.csv" [--accept-min-confidence 0.95] [--output review.csv]`
   Setelah konfirmasi, menulis CSV review baru berisi semua gambar: `image,original_label,suggested_label,confidence,reason,decision,final_label`. `suggested_label` terisi hanya pada baris yang `berbeda` dari label asli; `decision` kosong. Dengan `--accept-min-confidence`, baris berbeda yang keyakinannya setara atau lebih tinggi diisi `terima` lebih dulu. Ukur dulu akurasi model pada sampel sebelum memakai ambang.
2. Buka CSV review di Excel, saring `suggested_label` yang tidak kosong, lihat gambarnya, lalu isi `decision` dengan `terima` (pakai saran) atau `tolak` (tetap label asli).
3. `/relabel apply "D:\...\review.csv" [--output labels_final.csv]`
   Setelah konfirmasi, menulis CSV baru `image,label,original_label,changed`. Label berubah hanya pada baris `terima`. Baris `tolak` dan baris yang belum diputuskan memakai label asli. Kartu konfirmasi menampilkan jumlah perubahan per pasangan (misalnya `Aman -> Rusak: 120`), jumlah yang ditolak dan yang belum diputuskan.

Pengaman: keduanya hanya membuat file baru di folder yang diizinkan (file yang sudah ada ditolak), memeriksa kolom dan nilai `decision` (hanya `terima`, `tolak` atau kosong), dan tidak mengubah file sumber, label asli atau gambar. Folder gambar tidak dipindah atau diganti namanya; bila Anda memakai awalan nama file sebagai label, file label akhir inilah yang dipakai untuk melatih, bukan nama file.

Peringatan yang sama dengan audit: periksa aturan kompetisi tentang pemakaian VLM, dan catat pemakaian AI sebagai alat bantu di AI Declaration.

## Phase 18.18 - Tautan Chat di halaman lama

1. Halaman lama (Dashboard, Datasets, Runs, dan lainnya) sekarang punya tautan **Chat** di baris menu, jadi Anda bisa kembali ke chat.
2. Menu di atas halaman chat (Dashboard, Datasets, Runs) sekarang terbuka di **tab baru**, sehingga tab chat dan percakapan di layarnya tidak hilang.

Catatan tentang ingatan: percakapan yang tampil di layar hanya ada di tab itu. Ingatan agen (riwayat yang dipakai untuk menjawab) disimpan di dalam proses server selama server berjalan; ia hilang bila server dimatikan atau Anda mengetik `/clear`. Chat tidak menulis apa pun ke Obsidian; agen hanya membaca vault bila folder vault diberikan lewat `--vault`.

## Phase 18.19 - Konteks tersemat untuk agent

Agent (Gemma) tidak lagi harus menebak isi file konteks.

1. `/konteks "D:\...\DATASCAPE 2026.md"` membaca file itu (hanya di folder yang diizinkan, file rahasia tetap ditolak) dan menyematkannya: sampai 5000 karakter pertama masuk ke riwayat agent, dan setiap pesan berikutnya membawa pengingat berisi jalur lengkap file, sehingga agent bisa membacanya dengan `read_text_file` bila perlu.
2. `/konteks` tanpa argumen menampilkan file yang sedang tersemat dan awal isinya, agar Anda bisa memeriksanya.
3. `/konteks hapus` atau `/clear` melepas konteks tersemat.
4. Jawaban gambar (`/image`, pesan berisi gambar dan file konteks) kini mengingat jalur lengkap file konteks, bukan hanya namanya.

Batas: model kecil tetap bisa keliru. Bila jawaban tidak sesuai isi file, tanya ulang dengan "baca file konteks lalu jawab" atau periksa dengan `/konteks`. Konteks tersemat hanya hidup selama server berjalan dan tidak ditulis ke Obsidian.

## Phase 18.20 - Konteks tersemat dipakai model gambar

File yang disematkan dengan `/konteks` sekarang juga dipakai model gambar (Qwen3-VL):

1. `/image GAMBAR pertanyaan`: bila pesan tidak menyebut file konteks sendiri, file tersemat dipakai sebagai konteks (judul jawaban menampilkan nama filenya). Bila pesan menyebut file konteks, file itulah yang dipakai.
2. `/classify FOLDER [--audit] ...`: konteks boleh dihilangkan bila ada file tersemat; `/classify KONTEKS FOLDER` tetap bisa. Kartu konfirmasi menampilkan file konteks yang dipakai.
3. `/konteks hapus` atau `/clear` mematikan keduanya.

Pengingat aturan kompetisi: VLM hanya untuk audit data train. Jangan menjalankannya pada folder data test.

## Phase 18.21 - Tampilan baru dan Beranda

1. Semua halaman (Datasets, Competitions, Models, Runs, Experiments, Knowledge, Cross-tests) memakai tampilan yang sama dengan chat: bilah menu dengan halaman aktif yang disorot dan tombol **Chat** di paling kiri.
2. **Beranda** (`/`) kini ringkasan yang berguna: status agent, perintah, model gambar dan koneksi LM Studio, konteks yang tersemat, folder yang boleh dibaca, dan file hasil `/classify` dan `/relabel` yang dibuat sejak server dimulai. Tabel 18 tahap yang lama pindah ke `/stages` ("18 tahap" di menu). JSON `/api/overview` tidak berubah.
3. Halaman yang sumbernya belum diberikan (misalnya folder data) menampilkan petunjuk, misalnya `--data FOLDER`, bukan satu baris galat. Kode status HTTP tetap sama; rute `/api/...` tidak diubah.

Halaman-halaman ini tetap hanya membaca; mengubah file tetap hanya lewat chat dengan kartu konfirmasi. Daftar hasil terbaru hanya memuat file yang dibuat lewat chat sejak server dimulai.

## Phase 18.22 - Konteks tersemat disimpan

1. `/konteks FILE` sekarang mengingat **jalur** file itu di `config\chat_state.json`. Saat server dimulai ulang, file yang sama disematkan lagi otomatis (dibaca ulang dari disk, dengan aturan yang sama: hanya folder yang diizinkan, file rahasia ditolak, bukan file biner). Isi file tidak disimpan di file status.
2. `/clear` membersihkan percakapan dan riwayat agent tetapi **mempertahankan** konteks tersemat. Hanya `/konteks hapus` yang melepasnya (dan menghapusnya dari file status).
3. Bila file konteks dipindah atau dihapus, atau file status rusak, chat tetap mulai seperti biasa tanpa konteks.

Yang belum disimpan: teks percakapan di layar dan riwayat agent. Keduanya hilang saat server dimulai ulang; yang tersisa hanya konteks tersemat.

## Phase 18.23 - Banyak konteks dan PDF

**Banyak konteks (sampai 5 file)**
- `/konteks FILE` menyematkan satu file dan **mengganti** yang sebelumnya; `/konteks tambah FILE` **menambah** file lain.
- `/konteks` menampilkan daftar bernomor; `/konteks hapus 2` melepas nomor 2, `/konteks hapus` melepas semuanya.
- Agent dan model gambar memakai semua file tersemat (jatah karakter untuk agent dibagi rata; agent dapat membaca sisanya dengan `read_text_file`). `/classify FOLDER` memakai file nomor 1 sebagai konteks bila konteks tidak disebut.
- Daftar jalur disimpan di `config\\chat_state.json` dan dipulihkan saat server dimulai.

**PDF sebagai konteks**
- `/konteks "D:\\...\\file.pdf"` (juga `/read file.pdf`) membaca halaman yang berisi teks dengan pustaka `pypdf`. Bila belum terpasang, chat memberi tahu perintahnya: `.venv\\Scripts\\python.exe -m pip install pypdf`. Tidak ada yang dipasang otomatis.
- Halaman yang berupa gambar atau hasil scan tidak punya teks. `/konteks baca-gambar [FILE.pdf] [halaman, mis. 1,3-4]` meminta persetujuan Anda (kartu konfirmasi), lalu model gambar lokal membaca halaman itu satu per satu (maksimal 12 halaman per proses; butuh `pip install pymupdf` atau `pypdfium2`). Teks hasilnya disimpan di `config\\chat_pdf_cache.json` sehingga tiap halaman dibaca sekali, dan menjadi bagian konteks. Proses dapat dihentikan; halaman yang sudah terbaca tetap tersimpan.
- File PDF tidak pernah diubah. Model kecil bisa salah membaca: periksa bagian penting dengan `/read file.pdf`. Disarankan memuat model gambar dengan Context Length 8192 atau lebih.

## Phase 18.24 - Folder halaman diatur sekali

Halaman Datasets, Models, Runs, Experiments dan Knowledge membaca folder masing-masing. Dulu folder itu hanya bisa diberikan lewat opsi saat memulai server; kini ada tiga sumber, urutannya:

1. Opsi server: `--data`, `--models`, `--runs`, `--registry`, `--graph`, `--vault`.
2. `config\chat.json`, bagian `"folders"` (jalur absolut, atau relatif terhadap folder repo; tanda `/` boleh dipakai di Windows):
   `{ "folders": { "data": "D:/bebasajakatanya/DATASCAPE", "registry": "D:/folder/registry", "graph": "D:/folder/graph", "vault": "D:/folder/vault" } }`
3. Otomatis, bila di dalam repo ada folder bernama biasa: `registry` (juga `data/registry`, `experiments`), `graph` (juga `data/graph`, `knowledge`), `vault` (juga `obsidian`). Folder `data`, `models` dan `runs/ui` memakai nama bawaannya.

Nilai di config yang foldernya tidak ada tidak membuat server gagal mulai; Beranda dan `/folder` menyebutkan masalahnya. Folder vault yang diatur ikut menjadi folder yang boleh dibaca chat (hanya baca). Perubahan config berlaku setelah server dimulai ulang.

Beranda memuat tabel folder yang dipakai (dan dari mana asalnya), serta contoh pengisian bila ada yang kosong. `/folder` menampilkan daftar yang sama di chat. Tulisan lama "Not set. Start the server with --registry FOLDER." diganti petunjuk berbahasa Indonesia.

## Phase 18.25 - /konteks menambah, bukan mengganti

1. `/konteks FILE` sekarang **menambah** file ke daftar konteks (maksimal 5). Jika file itu sudah ada, isinya dibaca ulang. `/konteks tambah FILE` tetap berlaku sebagai sinonim.
2. `/konteks ganti FILE` mengganti seluruh daftar dengan satu file itu. `/konteks hapus [NOMOR]` melepas satu atau semuanya, dan `/konteks` menampilkan daftar bernomor.
3. `/find` dan `/grep` tidak lagi masuk ke folder lingkungan virtual yang namanya diawali `.venv` (misalnya `.venv_pose`) atau `venv_`.
4. Galat halaman Knowledge "cannot read the graph" kini tampil sebagai halaman dengan menu dan petunjuk (folder graph harus langsung berisi `graph.json`), bukan teks polos.

## Phase 18.26 - Halaman chat kedaluwarsa

Setiap kali server chat dimulai, ia membuat kunci acak baru yang dipakai halaman untuk mengirim pesan. Halaman yang dibiarkan terbuka dari server sebelumnya memakai kunci lama. Dulu itu tampil sebagai "bad token"; kini halaman menjelaskan bahwa ia kedaluwarsa karena server dimulai ulang dan meminta Anda menekan F5 (percakapan di layar hilang, konteks tersemat tetap ada). Pesan "Tidak tersambung ke server" juga menyebut cara menjalankan server lagi.

## Phase 18.27 - Aktivitas

Halaman baru **Aktivitas** (`/aktivitas`, juga ada di menu atas) menggambar graph pekerjaan penting yang sudah dilakukan di chat, dikelompokkan per kompetisi atau proyek (misalnya ARKAVIDIA, DATASCAPE). Nama proyek diambil dari folder pertama di bawah folder induk yang diizinkan.

Yang dicatat: konteks yang disematkan (`/konteks`), PDF yang dibaca model gambar, klasifikasi dan audit, file review dan label akhir (`/relabel`), Jupyter, dan perintah terminal yang Anda setujui lewat kartu konfirmasi. Alurnya terlihat: konteks dan folder data masuk ke pekerjaan, pekerjaan menghasilkan file CSV, dan file itu bisa dipakai pekerjaan berikutnya.

Yang tidak dicatat: melihat-lihat (`/ls`, `/read`, `/find`, `/grep`, `/folder`, `/status`), tanya-jawab biasa dengan agen, dan `/image`.

Hanya jalur, nama, dan angka yang disimpan, bukan isi file, di `config\chat_activity.jsonl`. Perintah: `/aktivitas` (daftar singkat) dan `/aktivitas hapus` (menghapus seluruh riwayat, dengan kartu konfirmasi). Halaman ini terpisah dari graph Stage 16 di halaman Knowledge. Gambarnya SVG dari server, tanpa script.

## Phase 18.28 - Pencarian vault otomatis

Setiap kali Anda bertanya ke agen, chat kini mencari sendiri di folder Obsidian (folder vault dari config, dan folder bernama `Obsidian` di dalam folder yang diizinkan, misalnya `D:\bebasajakatanya\Obsidian`) catatan `.md`, `.txt`, atau `.canvas` yang nama file, nama folder, atau isinya memuat kata dari pertanyaan. Sampai lima catatan terbaik dikirim ke agen sebagai petunjuk jalur, dan agen diminta membacanya sebelum menjawab. Ini berjalan walaupun tidak ada konteks yang disematkan dengan `/konteks`, misalnya untuk pertanyaan "apakah kamu masih ingat konteks datascape?".

Pencarian hanya membaca, memakai aturan folder dan daftar tolak yang sama dengan `/find`, dan kata umum seperti "konteks" atau "apakah" diabaikan. Bila tidak ada yang cocok, tidak ada yang ditambahkan.

## Phase 18.29 - Sortir gambar

Perintah baru `/sortir HASIL.csv --gambar FOLDER_GAMBAR --ke FOLDER_BARU` menyalin gambar ke subfolder per label, memakai CSV hasil `/classify` atau `/relabel apply` (kolom `image` dan `label`). Baris dengan label kosong atau status `tidak_pasti` masuk ke subfolder `tidak_pasti`.

Aturan keamanan: gambar hanya DISALIN (yang asli tidak dipindah atau diubah); `--ke` harus folder baru yang belum ada, di luar folder gambar, dan di dalam folder yang diizinkan; nama folder label dibersihkan dari pemisah jalur; gambar yang tidak ada dilewati dan dihitung; folder bernama test, tes, testing, atau uji ditolak karena model tidak boleh melabeli data test. Tidak ada yang disalin sebelum kartu konfirmasi disetujui, dan kartu menampilkan jumlah gambar per folder. Pekerjaan ini tercatat di halaman Aktivitas.

## Phase 18.30 - Batas token klasifikasi

`/classify` sebelumnya memaksa model gambar memakai paling banyak 400 token (mencari kelas dari konteks) dan 300 token (tiap gambar), mengabaikan `vision.max_tokens` di `config\chat.json`. Model yang berpikir dulu (varian thinking) kehabisan token dan memberi jawaban kosong. Kini nilai di config dipakai sebagai batas minimum: batasnya tidak pernah lebih kecil dari 400 dan 300, tetapi mengikuti config bila lebih besar.

## Phase 18.31 - Ambang keyakinan sortir

`/sortir` kini punya opsi `--min-confidence`, misalnya `--min-confidence 0.9` (atau `90`). Gambar yang keyakinannya di bawah ambang masuk ke folder `tidak_pasti`, walaupun modelnya memberi label. Kartu konfirmasi menampilkan berapa gambar yang diturunkan oleh ambang. Opsi ini hanya berlaku bila CSV punya kolom `confidence` (hasil `/classify`); CSV asli tidak diubah.

## Phase 18.32 - Catatan konteks

Perintah `/catatan "teks" [--ke NOMOR_ATAU_NAMA]`, atau kalimat biasa seperti `hei, tambahkan teks ini ke dalam konteks DATASCAPE "..."`, menambahkan catatan ke konteks yang tersemat. Catatan disimpan di file baru di samping konteks, bernama `<nama konteks>.catatan.md`; file konteks aslinya tidak pernah diubah. Sebelum menulis ada kartu konfirmasi yang menunjukkan file dan teksnya.

Agen dan `/classify` membaca catatan lebih dulu, baru isi file konteks, sehingga catatan tidak terpotong oleh batas karakter. Satu catatan paling panjang 2000 karakter dan seluruh catatan satu konteks 12000 karakter. Untuk menghapus catatan, hapus file `.catatan.md` dengan tangan; chat tidak pernah menghapus. Catatan untuk PDF belum didukung.

## Phase 18.33 - Konteks PDF diperbarui

Setelah model gambar selesai membaca halaman gambar dari PDF yang tersemat (`/konteks baca-gambar`), atau setelah catatan ditambahkan dengan `/catatan`, agen kini melupakan teks lama (misalnya penanda halaman yang belum dibaca) dan hanya memegang teks terbaru. Sebelumnya teks lama dan baru menumpuk sehingga agen kadang menjawab dari penanda lama.

Jatah karakter konteks dibagi dengan adil: file pendek tidak menghabiskan jatah, sisanya dipakai file yang lebih panjang. Jumlah total karakter konteks yang dipegang agen bisa diatur dengan `"pin_chars": 12000` di `config\chat.json` (2000 sampai 60000, bawaan 6000). Naikkan hanya bila "Context Length" model agen di LM Studio cukup besar.

## Phase 18.34 - Notebook dasar

Perintah `/notebook FOLDER_DATA [--ke FILE.ipynb] [--target KOLOM] [--id KOLOM]` menulis notebook baru (file `.ipynb`) untuk folder data yang berisi `train/`, `test/` (nama tabel sama), tabel lain, dan `sample_submission.csv`. Hanya baris pertama (judul kolom) tiap CSV yang dibaca untuk mendeteksi tabel utama, target (kolom yang ada di train tetapi tidak di test), dan kunci (kolom pertama `sample_submission.csv`). Ada kartu konfirmasi; notebook tidak dijalankan dan file yang sudah ada tidak pernah ditimpa. Bila `--ke` tidak ditulis, file dibuat di samping folder data.

Notebook adalah kerangka tetap, bukan karangan model: memuat tabel, ringkasan ukuran dan nilai kosong, sebaran target, penggabungan tabel lain (tabel dengan kunci unik digabung apa adanya, tabel dengan banyak baris per kunci diringkas per kunci), model dasar scikit-learn, validasi silang, dan file submission bertanda waktu mengikuti format `sample_submission.csv`. Perlu pandas dan scikit-learn di lingkungan Jupyter. Ganti `METRIC` di sel konfigurasi agar sama dengan aturan penilaian lomba. Buka dengan `/jupyter open`.

## Phase 18.35 - Folder notebook tetap

Folder tujuan `/notebook` bisa ditetapkan dengan `"notebook_dir": "D:/bebasajakatanya/ARKAVIDIA/notebooks"` di `config\chat.json`. Tanpa `--ke`, notebook dibuat di folder itu dengan nama `notebook_<nama folder data>.ipynb`; folder harus sudah ada dan berada di folder yang diizinkan. `--ke` tetap mengalahkan config, dan file yang sudah ada tidak pernah ditimpa.

## Phase 18.36 - Pasang paket (pip)

`/pip cek NOTEBOOK.ipynb` membaca daftar `import` di sel kode notebook (tanpa menjalankannya) dan melaporkan paket yang belum ada di Python yang menjalankan chat. Paket yang kurang dan ada di daftar putih langsung ditawarkan lewat kartu konfirmasi. `/pip pasang NAMA ...` menampilkan kartu konfirmasi berisi perintah persis `python -m pip install --disable-pip-version-check NAMA ...`; perintah baru berjalan setelah Anda menyetujuinya, lewat penjalan perintah chat (satu per satu, ada batas waktu dan tombol batal).

Keamanan: hanya nama biasa dari daftar putih (jupyterlab, pandas, numpy, scikit-learn, scipy, matplotlib, seaborn, lightgbm, xgboost, catboost, pypdf, pymupdf, pillow, dan sejenisnya) yang boleh dipasang; versi, alamat, dan opsi ditolak, paling banyak 12 nama sekali pasang. Tambahkan paket lain dengan `"pip_allow": ["nama"]` di `config\chat.json` bila Anda yakin. Tidak ada yang dipasang tanpa persetujuan.

## Phase 18.37 - Notebook hemat memori

Notebook yang dibuat `/notebook` kini aman untuk tabel besar (jutaan baris). Fitur disimpan sebagai float32, tabel mentah dibuang dari memori setelah fitur dibuat, validasi silang memakai contoh bertingkat (`MAX_ROWS_CV`, bawaan 200.000 baris), model akhir dilatih dengan contoh bertingkat (`MAX_ROWS_FIT`, bawaan 600.000 baris), dan prediksi test dilakukan per 100.000 baris. Kedua batas ada di sel konfigurasi; isi `None` untuk memakai semua baris bila RAM cukup. Notebook yang sudah dibuat tidak berubah: buat yang baru dengan `/notebook ... --ke NAMA_BARU.ipynb`.

## Phase 18.38 - Gabung tabel dan LightGBM

Perbaikan: tabel referensi yang ada di `train/` dan `test/` (misalnya pelanggan, kurir, hub) dulu ditumpuk sehingga kuncinya dobel dan isinya diringkas menjadi angka hitungan. Kini tabel yang sama persis dipakai sekali, baris kembar pada tabel referensi yang sebagian sama dibuang, dan kunci yang unik didahulukan. Notebook yang sudah dibuat tidak berubah: buat yang baru dengan `--ke NAMA_BARU.ipynb`.

Baru: `/notebook FOLDER_DATA --model lightgbm` menulis model dasar LightGBM (bawaan `hgb`, yaitu HistGradientBoosting dari scikit-learn). Pasang pustakanya dengan `/pip pasang lightgbm`.

## Phase 18.39 - Saran model

`/notebook saran FOLDER_DATA` menyarankan model tanpa menulis file: LightGBM bila tabel utama sekitar 100.000 baris atau lebih, CatBoost bila di bawah 50.000, selain itu model bawaan (`hgb`). Kartu konfirmasi `/notebook` juga menampilkan saran ini. Pilihan `--model` sekarang `hgb`, `lightgbm`, `xgboost`, atau `catboost`. Saran dihitung dari ukuran file dan 200 baris pertama tabel utama; ini aturan praktis, bukan hasil uji, jadi bandingkan skor validasi silang sebelum memilih.

## Phase 18.40 - Graph Aktivitas interaktif

Halaman `/aktivitas` kini menampilkan graph yang bisa digerakkan: geser titik atau latar, roda mouse untuk zoom, klik titik untuk detail dan menyorot sambungannya, klik ganda latar untuk kembali. Skripnya buatan sendiri, dikirim oleh server lokal ini (`/aktivitas.js`), tanpa pustaka dari internet dan tidak memakai Graphify. Hanya halaman ini yang diberi `script-src 'self'`; bila JavaScript mati, gambar statis tetap tampil. Data yang dicatat tidak berubah.

## Notebook untuk gambar tanpa label

`/notebook` juga menerima folder gambar yang semuanya data uji: satu gambar per Id, atau satu folder per Id berisi gambar sebelum dan sesudah (misalnya `pre.jpg` dan `post.jpg`), dengan contoh submission di folder yang sama atau di atasnya.

```
/konteks D:\ARKAVIDIA\task2.md
/notebook D:\ARKAVIDIA\Fenomena --ke D:\ARKAVIDIA\task2.ipynb
```

AI lokal (model `vision` di `config\chat.json`) membaca daftar kelas dari konteks yang disematkan dan menulis beberapa kalimat bahasa Inggris tentang ciri yang terlihat pada tiap kelas. AI tidak diberi gambar dan tidak memberi label. Kartu konfirmasi menampilkan semua kalimat itu; periksa dulu, karena kalimat menentukan hasil. Setelah notebook dibuat, kalimat bisa diubah di sel `PROMPTS`.

* `--kelas A,B,C`: daftar kelas ditulis sendiri.
* `--deskripsi FILE.json`: pakai kalimat dari file seperti `config/zero_shot_disaster.json`, tanpa AI.

Isi notebook adalah kerangka tetap yang sudah diuji: SigLIP 2 (ditambah RemoteCLIP bila konteks menyebut citra udara atau satelit), tebakan awal, koreksi dengan pseudo-label, gambar contoh per kelas, dan file submission. Perlu GPU, `torch`, `transformers`, dan aturan lomba yang mengizinkan model pretrained. Tanpa label, notebook tidak bisa menghitung skornya sendiri. Untuk data latih berlabel pakai `src.vision.fold_finetune`.

Dari terminal: `python -m src.notebook images --images FOLDER --context task2.md --output task2.ipynb`.
