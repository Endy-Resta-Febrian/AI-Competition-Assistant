# Stage 19 dan sesudahnya

## Stage 19: Task Intelligence (fase 19.1-19.10)
- 19.1-19.3: aturan dan OCR teks untuk memahami tugas kompetisi, lalu dibuat lebih tahan terhadap input berantakan.
- 19.4: notebook pelatihan.
- 19.5-19.6: jendela aturan dan fitur dari laporan.
- 19.7-19.8: ensemble turunan dan CatBoost.
- 19.9: fitur silang dan agregat untuk status pengiriman.
- 19.10: blend hasil cross-validation.
- Baseline status pengiriman di `scripts/shipment_status/baseline.py`.

## Model switching (LM Studio, 6 GB VRAM)
- config\models.json: satu tempat id model per tugas (agent, code, vision, embedding).
- src\router\model_manager.py: muat/bongkar model lewat REST API LM Studio, cadangan lewat CLI lms.
- Perintah /model; /agent, /ask, dan chat berpindah model otomatis.
- Review label vision berpindah otomatis ke Qwen3-VL (flag --no-switch untuk mematikan).
- Dokumen: docs\model_switching.md.

## Perintah /vision
- /vision gambar.png pertanyaan (maksimal 4 gambar); memuat profil vision otomatis.
- Dokumen: docs\vision_chat.md.

## Perintah /reason, /auto, dan tool CSV
- /reason: model reasoning lokal untuk merangkum dan menulis. Dokumen: docs/reason_command.md.
- /auto: path file di awal pesan diarahkan ke alat yang cocok. Dokumen: docs/auto_routing.md.
- Tool CSV baca-saja untuk /agent. Dokumen: docs/agent_data_tools.md.

## Phase 20: Obsidian dan Graphify (2026-12-20)
- 20: `python -m src.integrations` membaca registry obsidianmd/obsidian-releases dan menjalankan Graphify-Labs/graphify (hanya kode, lokal, tanpa LLM).
- 20.1: vault pengetahuan otomatis saat /quit, dan perintah /vault.
- 20.2-20.3: vault dari folder artifacts, dengan nama pendek dan tautan antar-run.
- Dokumen: docs/integrations/README.md.

## Phase 18.7-18.38: halaman chat (2026-12-20 sampai 2026-12-23)
- 18.7-18.12: chat dengan menu garis miring, perintah terminal lewat kartu konfirmasi, baca gambar dan dokumen.
- 18.13-18.17: /classify, audit label, /relabel, dan Jupyter.
- 18.18-18.28: tampilan baru, konteks tersemat (termasuk PDF), halaman Aktivitas, dan pencarian vault.
- 18.29-18.38: /sortir, /catatan, /notebook, dan /pip.
- Dokumen: docs/ui/CHAT.md.

## Perbaikan tabular (2026-12-23, PR 1)
- Notebook core-3 berjalan tanpa repo.
- Mode cv menyimpan model tiap fold, sehingga predict, notebook, dan report tidak perlu melatih ulang.
- CatBoost ikut dilatih ulang dengan --refit.

## Pembagian video per subjek (2026-12-23, PR 2)
- `--group-from-folder` dan `--group-column` menjaga semua klip satu orang di sisi yang sama, train atau valid.
- Dokumen: docs/video/README.md.

## Mesin sandi (2026-12-25)
- `src/nlp/few_shot_cipher.py`: Transformer tingkat huruf yang dilatih dari nol untuk meniru mesin sandi dari beberapa contoh, dengan dua tebakan per query.
- Notebook: `notebooks/cipher_machines.ipynb`. Dokumen: docs/nlp/README.md.

## Prioritas audit klaim (2026-12-25)
- Alur kompetisi menerima `metadata.reviewed_findings`, kolom `excluded_columns` yang masih ada di test, dan kolom ordinal numerik pada evaluasi akhir.
- Notebook: `notebooks/audit_priority.ipynb`. Dokumen: docs/competition/README.md.

## Perintah /code (2026-12-27)
- Model kode menulis skrip pendek di atas modul yang sudah dites (`src/code_assistant/kit.py`), skrip diperiksa, dicoba di sampel, lalu dijalankan di semua data. Error dikirim balik ke model, bawaan maksimal 3 perbaikan.
- `result.improve()`: penyetelan dan penggabungan model dengan batas waktu (PR 29).
- Validasi menurut waktu, serta fitur dari kolom tanggal dan teks bebas (PR 29).
- `/code lanjutkan ...`: mengubah skrip terakhir dan membandingkan skornya (PR 30).
- Seleksi fitur stepwise, forward, dan backward di dalam tiap fold, dibandingkan dengan semua fitur (`selection=`).
- Dokumen: docs/code_command.md.
