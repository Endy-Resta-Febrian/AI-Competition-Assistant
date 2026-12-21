"""/vision command: ask the local vision model (profile 'vision') about images.

Usage in the assistant::

    /vision gambar.png Apa isi gambar ini?
    /vision "D:\\folder dengan spasi\\foto.jpg" Ada berapa orang?
    /vision a.png b.png Apa bedanya?
    /vision Pertanyaan teks saja ke model vision

Before sending, the 'vision' profile of config/models.json is loaded (other
big models are unloaded, see src/router/model_manager.py). The next /agent,
/ask or chat switches back to its own model by itself.

Each /vision call is one question (no history), so the vision model's small
context (4096 tokens) is not filled up. Images are only read, never changed.
Only localhost endpoints are accepted.
"""

import base64
import io
import json
import mimetypes
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from src.orchestrator.model_commands import ensure_task_model
from src.router.factory import validate_local_base_url

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VISION_LABELING_PATH = PROJECT_ROOT / "config" / "vision_labeling.json"

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff")
MAX_IMAGES = 4
MAX_IMAGE_SIDE = 1024           # longest side after downscaling (Pillow)
MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_RAW_BYTES_WITHOUT_PILLOW = 4 * 1024 * 1024
MAX_TOKENS = 1024
TEMPERATURE = 0.2
DEFAULT_QUESTION = "Jelaskan isi gambar ini secara singkat dan jelas."
SYSTEM_PROMPT = (
    "Kamu asisten yang melihat gambar dengan teliti. Jawab dalam bahasa yang "
    "sama dengan pertanyaan. Kalau sesuatu tidak terlihat jelas di gambar, "
    "katakan terus terang."
)

VISION_HELP = """Perintah /vision (model vision, profil 'vision' di config/models.json):
  /vision GAMBAR [GAMBAR ...] PERTANYAAN   Tanya tentang 1-4 gambar
  /vision PERTANYAAN                       Pertanyaan teks saja ke model vision
  /vision auto on|off                      Deteksi otomatis path gambar di chat biasa (sesi ini)
Chat biasa yang DIAWALI path gambar otomatis dikirim ke model vision:
  D:\\data\\foto.jpg Ada berapa orang?      (sama dengan /vision ...)
Pesan berikutnya tanpa gambar kembali ke model chat (Qwen coder), yang
juga mengetahui jawaban vision tadi.
Contoh:
  /vision gambar.png Apa isi gambar ini?
  /vision "D:\\data folder\\foto.jpg" Ada berapa orang di foto?
  /vision a.png b.png Apa bedanya?
Format: png, jpg, jpeg, webp, bmp, gif, tif. Path dengan spasi: pakai tanda kutip.
Tanpa pertanyaan, model menjelaskan isi gambar. Setiap /vision berdiri sendiri
(tanpa riwayat). Perintah berikutnya (/agent, /ask, chat) memuat modelnya sendiri."""

_EXT_PATTERN = "|".join(re.escape(ext[1:]) for ext in IMAGE_EXTENSIONS)
_SPACED_PATH = re.compile(rf"\.(?:{_EXT_PATTERN})(?=\s|$)", re.IGNORECASE)
_ANY_IMAGE_TOKEN = re.compile(rf"\S\.(?:{_EXT_PATTERN})(?=\s|$|[\"'])", re.IGNORECASE)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class VisionCommandError(ValueError):
    """Bad /vision input (shown to the user as one line)."""


# ---------------------------------------------------------------- parsing
def _is_image_name(text):
    return text.lower().endswith(IMAGE_EXTENSIONS)


def _resolve(text, base_dir=None):
    path = Path(text).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    return path


def parse_vision_arguments(arguments, base_dir=None):
    """Split '/vision' arguments into (list of image Paths, question).

    Images come first. A path with spaces works with quotes, or without quotes
    when the file exists. A missing image file is an error (nothing is sent).
    """
    rest = (arguments or "").strip()
    images = []
    while rest and len(images) < MAX_IMAGES + 1:
        candidate = None
        remainder = rest
        if rest[0] in "\"'":
            end = rest.find(rest[0], 1)
            if end == -1:
                raise VisionCommandError("Tanda kutip path gambar tidak ditutup.")
            quoted = rest[1:end]
            if not (_is_image_name(quoted) or _resolve(quoted, base_dir).is_file()):
                break  # quoted text, not an image: part of the question
            candidate, remainder = quoted, rest[end + 1:]
        else:
            first = rest.split(None, 1)[0]
            if _is_image_name(first):
                candidate, remainder = first, rest[len(first):]
            else:
                for match in _SPACED_PATH.finditer(rest):
                    spaced = rest[:match.end()]
                    if _resolve(spaced, base_dir).is_file():
                        candidate, remainder = spaced, rest[match.end():]
                        break
        if candidate is None:
            break
        path = _resolve(candidate, base_dir)
        if not path.is_file():
            raise VisionCommandError(
                f"Gambar tidak ditemukan: {candidate}. Cek path-nya; pakai tanda kutip bila ada spasi.")
        images.append(path)
        rest = remainder.strip()

    if len(images) > MAX_IMAGES:
        raise VisionCommandError(f"Maksimal {MAX_IMAGES} gambar per /vision.")
    if not images:
        token = _ANY_IMAGE_TOKEN.search(rest)
        if token:
            raise VisionCommandError(
                "Path gambar harus di awal dan filenya harus ada, misalnya: "
                "/vision gambar.png pertanyaan")
    question = rest.strip()
    if not question:
        if not images:
            raise VisionCommandError("Pertanyaan kosong.")
        question = DEFAULT_QUESTION
    return images, question


# ---------------------------------------------------------------- images
def encode_image(path, max_side=MAX_IMAGE_SIDE):
    """Return a data URI. Downscales to max_side with Pillow when it is installed."""
    path = Path(path)
    size = path.stat().st_size
    if size == 0:
        raise VisionCommandError(f"File gambar kosong: {path.name}")
    if size > MAX_FILE_BYTES:
        raise VisionCommandError(f"File gambar terlalu besar (> 25 MB): {path.name}")
    raw = path.read_bytes()
    try:
        from PIL import Image
    except ImportError:
        Image = None
    if Image is not None:
        try:
            with Image.open(io.BytesIO(raw)) as image:
                image.seek(0)
                image = image.convert("RGB")
                image.thumbnail((max_side, max_side))
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=90)
        except Exception as error:
            raise VisionCommandError(f"Gambar tidak bisa dibaca ({path.name}): {error}") from error
        payload, mime = buffer.getvalue(), "image/jpeg"
    else:
        if len(raw) > MAX_RAW_BYTES_WITHOUT_PILLOW:
            raise VisionCommandError(
                f"{path.name} lebih dari 4 MB dan Pillow belum terpasang untuk mengecilkannya.")
        payload = raw
        mime = mimetypes.guess_type(str(path))[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"


def build_messages(question, data_uris):
    content = [{"type": "text", "text": question}]
    content += [{"type": "image_url", "image_url": {"url": uri}} for uri in data_uris]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


# ---------------------------------------------------------------- settings + client
def resolve_vision_settings(assistant, vision_labeling_path=None):
    """Return dict(model, base_url, timeout) for the vision model, or raise."""
    switcher = getattr(assistant, "model_switcher", None)
    if switcher is not None and "vision" in switcher.config.get("profiles", {}):
        return {
            "model": switcher.config["profiles"]["vision"]["model"],
            "base_url": validate_local_base_url(switcher.config["base_url"]),
            "timeout": float(switcher.config.get("timeout_seconds", 300)),
        }
    path = Path(vision_labeling_path) if vision_labeling_path else VISION_LABELING_PATH
    if path.exists():
        with path.open("r", encoding="utf-8-sig") as handle:
            raw = json.load(handle)
        model = raw.get("model") if isinstance(raw, dict) else None
        if isinstance(model, str) and model.strip():
            return {
                "model": model.strip(),
                "base_url": validate_local_base_url(raw.get("base_url", "http://localhost:1235/v1")),
                "timeout": float(raw.get("timeout_seconds", 300)),
            }
    raise VisionCommandError(
        "Profil 'vision' tidak ada. Tambahkan profil 'vision' di config/models.json.")


class VisionChatClient:
    """Minimal OpenAI-compatible chat call with image parts (LM Studio)."""

    def __init__(self, base_url, model, timeout=300.0, opener=None):
        self.base_url = validate_local_base_url(base_url).rstrip("/")
        self.model = model
        self.timeout = timeout
        self._opener = opener or urlopen

    def ask(self, messages):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
            "stream": False,
        }
        request = Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with self._opener(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LM Studio HTTP error {error.code}: {detail[:500]}") from error
        except URLError as error:
            raise ConnectionError(f"Cannot connect to LM Studio: {error}") from error
        try:
            content = result["choices"][0]["message"].get("content")
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            raise RuntimeError("LM Studio returned an invalid completion.") from error
        text = content if isinstance(content, str) else ""
        return _THINK.sub("", text).strip()


# ---------------------------------------------------------------- auto detection
def looks_like_image_message(text):
    """True when a plain chat message STARTS with an image path (quoted or not).

    Commands (leading '/') never count. Only the very first token is checked, so
    a sentence that merely mentions 'foto.png' later is not sent to the vision model.
    """
    text = (text or "").strip()
    if not text or text.startswith("/"):
        return False
    if text[0] in "\"'":
        end = text.find(text[0], 1)
        return end > 1 and _is_image_name(text[1:end])
    return _is_image_name(text.split(None, 1)[0])


def vision_auto_applies(assistant, text):
    return bool(getattr(assistant, "vision_auto", True)) and looks_like_image_message(text)


def remember_exchange(assistant, question, names, answer):
    """Add the vision exchange to the chat history so a follow-up question
    (answered by the chat model) knows what the vision model said."""
    conversation = getattr(assistant, "conversation", None)
    history = getattr(conversation, "_history", None)
    if not isinstance(history, list) or not answer:
        return
    history.append({"role": "user", "content": f"[Gambar: {names}] {question}"})
    history.append({"role": "assistant", "content": f"(jawaban model vision) {answer}"})
    limit = getattr(conversation, "max_turns", 10) * 2
    if limit > 0 and len(history) > limit:
        del history[:len(history) - limit]


def _handle_auto_toggle(assistant, arguments):
    parts = arguments.split()
    if len(parts) == 2 and parts[0] == "auto" and parts[1] in ("on", "off"):
        assistant.vision_auto = parts[1] == "on"
        print(f"[vision] Deteksi gambar otomatis {'aktif' if assistant.vision_auto else 'mati'} untuk sesi ini.")
        return True
    if parts == ["auto"]:
        state = "aktif" if getattr(assistant, "vision_auto", True) else "mati"
        print(f"[vision] Deteksi gambar otomatis: {state}. Ubah: /vision auto on|off")
        return True
    return False


# ---------------------------------------------------------------- command
def run_vision(assistant, arguments, client_factory=VisionChatClient, base_dir=None):
    """Answer one /vision request. Returns the answer, or None on error. Never raises."""
    if not (arguments or "").strip() or arguments.strip() in ("help", "-h", "--help"):
        print(VISION_HELP)
        return None
    if _handle_auto_toggle(assistant, arguments.strip()):
        return None
    try:
        images, question = parse_vision_arguments(arguments, base_dir)
        settings = resolve_vision_settings(assistant)
        data_uris = [encode_image(path) for path in images]
    except (VisionCommandError, OSError, ValueError) as error:
        print(f"\nVision error: {error}")
        return None

    switch = ensure_task_model(assistant, "vision")
    if switch is not None and not switch.ok:
        print("Vision dibatalkan: model vision belum siap. Cek LM Studio atau /model use vision.")
        return None

    names = ", ".join(path.name for path in images) or "tanpa gambar"
    print(f"\nMengirim ke model vision {settings['model']} ({names})...")
    try:
        client = client_factory(settings["base_url"], settings["model"], settings["timeout"])
        answer = client.ask(build_messages(question, data_uris))
    except Exception as error:  # report, keep the CLI alive
        print(f"\nVision error: {error}")
        return None
    print(f"\nVision > {answer or '(jawaban kosong)'}")
    remember_exchange(assistant, question, ", ".join(path.name for path in images) or "-", answer)
    return answer


def handle_vision_command(assistant, arguments):
    return run_vision(assistant, arguments)
