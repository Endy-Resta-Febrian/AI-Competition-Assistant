"""Automatic routing of chat messages that START with a file path.

Plain chat messages (not commands) whose first token is a path are sent to the
tool that fits the file, and that tool switches the model by itself:

    gambar.png apa ini?          -> /vision   (handled in vision_commands)
    catatan.md rangkum           -> /reason --file catatan.md rangkum
    data.csv                     -> /inspect data.csv   (reads only, no model)
    data.csv kolom apa saja?     -> /agent  (the agent has the CSV tools)
    suara.wav / klip.mp4         -> metadata (format, durasi, ...); reads only, no model

Only the first token counts: "lihat data.csv" stays a normal chat message.
Commands (leading '/') never route. ``/auto off`` (this session) turns all
automatic routing off, ``/auto on`` turns it on, ``/auto`` shows the state.
Nothing here writes files.
"""

from src.orchestrator.reason_commands import run_reason
from src.orchestrator.vision_commands import IMAGE_EXTENSIONS

TEXT_EXTENSIONS = (".md", ".txt", ".log")
TABLE_EXTENSIONS = (".csv",)
AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".ogg", ".m4a")
VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm")
MEDIA_FIELDS = {
    "audio": ("status", "error", "flags", "container", "codec", "sample_rate", "channels", "bit_depth",
              "duration_seconds", "size_bytes", "peak_dbfs", "rms_dbfs", "sha256"),
    "video": ("status", "error", "flags", "container", "video_codec", "audio_codec", "width", "height",
              "rotation", "fps", "fps_mode", "num_frames", "duration_seconds", "has_audio", "bit_rate",
              "size_bytes", "sha256"),
}
DEFAULT_TEXT_QUESTION = "Rangkum teks bahan di atas dengan singkat dan jelas, dalam bahasa yang sama dengan teks."

AUTO_HELP = """Perintah /auto (deteksi file otomatis untuk chat biasa, sesi ini saja):
  /auto            Tampilkan status
  /auto on|off     Nyalakan/matikan semua deteksi otomatis (gambar, teks, CSV, audio, video)
Pesan chat yang DIAWALI path file diarahkan sesuai jenis file:
  gambar.png apa ini?        -> /vision
  catatan.md rangkum         -> /reason --file catatan.md rangkum   (md, txt, log)
  data.csv                   -> /inspect data.csv
  data.csv kolom apa saja?   -> /agent (tool: nilai kosong, ringkasan kolom, rata-rata per grup)
  suara.wav / klip.mp4       -> metadata saja (format, durasi, dll; tanpa model)
Hanya token pertama yang dihitung; kalimat yang menyebut file di tengah tetap chat biasa."""


def leading_path(text):
    """Return (path_text, rest) for a message that starts with a path token, else (None, text)."""
    text = (text or "").strip()
    if not text or text.startswith("/"):
        return None, text
    if text[0] in "\"'":
        end = text.find(text[0], 1)
        if end <= 1:
            return None, text
        return text[1:end], text[end + 1:].strip()
    parts = text.split(None, 1)
    return parts[0], (parts[1].strip() if len(parts) > 1 else "")


def file_kind(path_text):
    lowered = (path_text or "").lower()
    if lowered.endswith(TEXT_EXTENSIONS):
        return "text"
    if lowered.endswith(TABLE_EXTENSIONS):
        return "table"
    if lowered.endswith(IMAGE_EXTENSIONS):
        return "image"
    if lowered.endswith(AUDIO_EXTENSIONS):
        return "audio"
    if lowered.endswith(VIDEO_EXTENSIONS):
        return "video"
    return None


def inspect_media(kind, path_text):
    """Read-only metadata of an audio/video file as an ordered dict (no model, nothing written)."""
    if kind == "audio":
        from src.audio.audio_inspector import inspect_audio_file

        record = inspect_audio_file(path_text, compute_hash=False, analyze_signal=True, max_signal_seconds=60)
    else:
        from src.video.video_inspector import inspect_video_file

        record = inspect_video_file(path_text, compute_hash=False)
    return {name: record.get(name) for name in MEDIA_FIELDS[kind] if record.get(name) not in (None, [], "")}


def route_file_message(assistant, text):
    """Handle text/CSV path messages. Returns True when the message was handled.

    Images are not handled here (vision_commands does that); a message that
    does not start with a text/CSV path returns False and goes on as chat.
    """
    if not getattr(assistant, "file_auto", True):
        return False
    path_text, rest = leading_path(text)
    if path_text is None or '"' in path_text:
        return False
    kind = file_kind(path_text)
    if kind == "text":
        print(f"[auto] file teks -> /reason --file {path_text}")
        question = rest or DEFAULT_TEXT_QUESTION
        run_reason(assistant, f'--file "{path_text}" {question}')
        return True
    if kind == "table":
        if not rest:
            print(f"[auto] CSV -> /inspect {path_text}")
            try:
                assistant.inspect(path_text)
            except Exception as error:
                print(f"\nInspection error: {error}")
            return True
        print("[auto] CSV + pertanyaan -> /agent")
        try:
            assistant.run_agent(text.strip())
        except Exception as error:
            print(f"\nAgent error: {error}")
        return True
    if kind in ("audio", "video"):
        print(f"[auto] {kind} -> metadata (baca saja, tanpa model)")
        if rest:
            print("[auto] Pertanyaan diabaikan: untuk audio/video baru metadata yang dibaca, isinya belum dipahami model.")
        try:
            info = inspect_media(kind, path_text)
        except Exception as error:
            print(f"\nInspection error: {error}")
            return True
        print(f"\n=== {kind.upper()} INSPECTION ===")
        print(f"path: {path_text}")
        for name, value in info.items():
            print(f"{name}: {value}")
        return True
    return False


def auto_state(assistant):
    return {
        "gambar": bool(getattr(assistant, "vision_auto", True)),
        "file": bool(getattr(assistant, "file_auto", True)),
    }


def handle_auto_command(assistant, arguments):
    parts = (arguments or "").split()
    if not parts:
        state = auto_state(assistant)
        print("[auto] Deteksi otomatis (sesi ini): "
              f"gambar {'aktif' if state['gambar'] else 'mati'}, "
              f"file teks/CSV/audio/video {'aktif' if state['file'] else 'mati'}. Ubah: /auto on|off")
        return
    if len(parts) == 1 and parts[0] in ("on", "off"):
        enabled = parts[0] == "on"
        assistant.vision_auto = enabled
        assistant.file_auto = enabled
        print(f"[auto] Semua deteksi otomatis {'aktif' if enabled else 'mati'} untuk sesi ini.")
        return
    print(AUTO_HELP)
