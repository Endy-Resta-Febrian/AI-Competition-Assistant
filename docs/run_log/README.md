# Catatan percobaan dan laporan error

Semua hasil ada di folder `logs\run_log`. Folder ini tidak masuk Git dan tidak
pernah dikirim ke mana pun.

| File | Isi |
|---|---|
| `percobaan.xlsx` | Satu baris per percobaan: skor, setelan, submission, durasi, VRAM. Sheet `Gagal` berisi percobaan yang gagal |
| `laporan_error.txt` | Kondisi laptop, hasil cek data, dan 10 error terakhir. **Ini file yang dikirim kalau butuh bantuan** |
| `runs\` | Data asli kedua file di atas, satu JSON per percobaan |

## Sebelum mulai

```powershell
.\.venv\Scripts\python.exe -m src.run_log check --data "D:\data\lomba"
```

Yang diperiksa: Python, paket, GPU dan sisa VRAM, PyTorch (dengan hitungan
sungguhan di GPU), RAM, disk, LM Studio, lalu folder data: file kosong, sampai
200 gambar contoh, dan format CSV. `--data` boleh lebih dari satu folder.
Perbaiki yang `GAGAL` dulu. `AWAS` boleh dilanjutkan, tetapi baca alasannya.

## Selama tes

Tidak ada yang perlu ditambahkan. Pakai perintah seperti biasa. Perintah
training dan prediksi berikut tercatat sendiri:

* `src.vision.fold_finetune`, `classification_baseline`, `panoptic_finetune`, `zero_shot_pairs`
* `src.nlp.fold_finetune`, `few_shot_cipher`, `text_pipeline`
* `src.audio.audio_pipeline`, `src.video.video_pipeline`, `src.multimodal.multimodal_pipeline`
* `src.pretrained`, `src.exam_cheating`, `src.task_intelligence`, `src.shared_training`
* di terminal asisten: `/code`, `/task`, `/multimodal`, `/shared-training`, `/regression`, `/competition`,
  `/technical-evaluation`, `/dataset-intelligence`, `/eda`, `/inspect`

Perintah yang berhasil masuk tabel kalau menghasilkan skor atau submission.
Submission mendapat skor validasi dari model yang membuatnya. Yang gagal selalu
tercatat. Kalau program mati mendadak (terminal ditutup, RAM habis), statusnya
menjadi `terputus` saat catatan dibuka berikutnya.

## Setelah submit

```powershell
.\.venv\Scripts\python.exe -m src.run_log list
.\.venv\Scripts\python.exe -m src.run_log score 12 0.5869 --private 0.5854
.\.venv\Scripts\python.exe -m src.run_log note 12 "fold sama dengan nomor 9"
.\.venv\Scripts\python.exe -m src.run_log show 12
```

`12` adalah nomor dari `list`. Jangan mengetik di file Excel: file itu ditulis
ulang setelah setiap percobaan, jadi dikunci. Filter tetap bisa dipakai. Kalau
file sedang terbuka di Excel, tabel diperbarui setelah file ditutup.

Di terminal asisten semua perintah ini tersedia sebagai `/log`, misalnya
`/log check --data D:\data\lomba`.

## Isi laporan error

* Traceback hanya berisi baris program, bukan data.
* Nilai di dalam pesan error diganti, misalnya `No single test image for sample id <name>`
  atau `could not convert string to float: '<12 huruf>'`.
* Kata sandi, token, alamat email dan folder pengguna Windows disembunyikan.
* Perintah ditulis seperti yang diketik, termasuk nama folder data dan nama kolom.

Penyembunyian ini memakai pola, jadi baca filenya sekali sebelum mengirim.

## Batasan

* Notebook yang dijalankan di Jupyter tidak tercatat. Kirim pesan error dari selnya.
* Skor di tabel adalah skor validasi yang dilaporkan masing-masing perintah. Bandingkan
  hanya kalau metrik dan pembagian datanya sama.
* Ini catatan ringan untuk semua perintah. [Stage 15](../experiment_management/README.md)
  tetap dipakai untuk run Stage 13 dan 14 yang butuh hash dan bukti reproduksi.
* `AICA_RUN_LOG=off` mematikan catatan; nilai lain memindahkan foldernya.
