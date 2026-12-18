# Stage 19 dan sesudahnya

## Stage 19: Task Intelligence (fase 19.1-19.10)
- 19.1-19.3: aturan dan OCR teks untuk memahami tugas kompetisi, lalu dibuat lebih tahan terhadap input berantakan.
- 19.4: notebook pelatihan.
- 19.5-19.6: jendela aturan dan fitur dari laporan.
- 19.7-19.8: ensemble turunan dan CatBoost.
- 19.9: fitur silang dan agregat Task 1.
- 19.10: blend hasil cross-validation.
- Baseline Task 1 ARKAVIDIA 11 / Datavidia 11 di deliveries\arkavidia11\task1.

## Model switching (LM Studio, 6 GB VRAM)
- config\models.json: satu tempat id model per tugas (agent, code, vision, embedding).
- src\router\model_manager.py: muat/bongkar model lewat REST API LM Studio, cadangan lewat CLI lms.
- Perintah /model; /agent, /ask, dan chat berpindah model otomatis.
- Review label vision berpindah otomatis ke Qwen3-VL (flag --no-switch untuk mematikan).
- Dokumen: docs\model_switching.md.

## Perintah /vision
- /vision gambar.png pertanyaan (maksimal 4 gambar); memuat profil vision otomatis.
- Dokumen: docs\vision_chat.md.
