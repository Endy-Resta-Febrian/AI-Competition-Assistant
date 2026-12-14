"""Text clean-up for OCR output (Phase 19.3).

OCR of dark screenshots often loses the spaces (``Setiaptimwajibmenyerahkan``),
misreads a letter or drops a line. This module does three small, deterministic
things so that the rest of the pipeline does not depend on clean text:

* ``norm`` - lower case, letters and digits only (compare texts without
  caring about spaces, case or punctuation);
* ``approx_contains`` - find a word with at most ``k`` wrong letters in a
  normalised text (OCR typos such as ``dilarnag``);
* ``respace`` - put spaces back into long tokens with a word list
  (Indonesian and English words that appear in competition rules, plus the
  names of the columns, tables and classes of the data).

``rule_is_clean`` decides whether a sentence is fit to be shown as a rule.
"""

import re
import unicodedata

WORDS = set("""
yang dan di ke dari untuk pada dengan atau oleh dalam akan dapat harus wajib tidak boleh dilarang bukan adalah ini itu
setiap semua satu dua tiga empat lima enam tujuh sebuah para saat jika agar serta karena sebagai antara lain misalnya
tim peserta penyelenggara panitia kompetisi lomba tugas data tabel kolom baris berkas file model pelatihan latih melatih
inferensi prediksi memprediksi hasil keluaran submission notebook kode fitur pemrosesan penggabungan pembuatan
pengembangan menghasilkan dihasilkan menjalankan dijalankan menyerahkan diserahkan sertakan menyertakan disertakan
simpan menyimpan disimpan tersedia publik bobot sumber versi modifikasi modifikasinya dicantumkan mencantumkan
dijelaskan menjelaskan menjelaskan dimasukkan dimasukkan manual secara label mengisi diisi hardcoding mengirim dikirim
dianggap anggap dinilai nilai metrik skor evaluasi tujuan deskripsi kelas status pengiriman paket pelanggan kurir
awal akhir ulang dari batas penggunaan metode menggunakan digunakan gunakan dilarang dibolehkan diperbolehkan izin
diizinkan izinkan mengembangkan kembangkan jalankan proses pemrosesan buat membuat dibuat tanpa melatih dilatih
sendiri tersebut berikut sesuai ketentuan aturan penafsiran hubungi kanal resmi memuat dimuat format lain
foundation tabular generatif generative ai llm automl hanya jika bobotnya tersedia untuk publik dijalankan sendiri
oleh tim sumber versi serta modifikasinya perlu dicantumkan di notebook peserta harus mengembangkan menjalankan
proses pelatihan serta inferensi digunakan setiap wajib menyerahkan notebook menjelaskan pemrosesan data
penggabungan tabel pembuatan fitur pengembangan model pelatihan cara menghasilkan prediksi dapat dijalankan
melakukan tanpa melatih ulang dari awal simpan dan sertakan berkas model bersama notebook format yang dapat diterima
antara lain misalnya xgboost lightgbm atau yang dapat dimuat untuk menjalankan model tanpa pelatihan ulang
harus menyimpan kode yang menghasilkan keluaran yang ditampilkan hasil prediksi yang dimasukkan secara manual
tidak dianggap sebagai keluaran model jelaskan dependensi langkah yang diperlukan agar penyelenggara dapat memuat
serta menjalankan inferensi tim yang mengikuti dianggap telah membaca menyetujui aturan ini untuk pertanyaan
mengenai kepada melalui
the a an of to in on for and or not be is are must should may can only is used use using must not allowed
prohibited forbidden external pretrained public weights model models prediction predictions label labels notebook
submission team teams participants data train test training inference train generate generated produce produced
manually hardcode hardcoding sample file files format version source source modification mention include
required require requires explain describe code output results result score metric evaluation
konten cuplikan operasional jaringan ekspedisi antarpulau beserta layanan jenis promo pemindaian kaki rute tagihan sembilan
saling berelasi lewat basis kecil kelas deskripsi pengirim dikembalikan dikembalikan rusak selama perjalanan hilang
berakhir klaim normal alamat konfirmasi perbaikan diselesaikan tertunda kendala penumpukan hub keterlambatan transit
gagal diantar percobaan pertama selesai insiden prediksikan setiap nilai salah satu diatas dinilai macro score
mengikuti penyelenggaraan penggunaan pengguna program pengirim pelanggan kurir jalan awal akhir sebelum sesudah
""".split())
WORDS |= {w for w in "ke ini itu ada".split()}
MIN_PIECE = 3
SHORT_OK = {"di", "ke", "of", "to", "is", "or", "be", "ai"}


def norm(text):
    """Lower case, accents removed, letters and digits only."""
    t = unicodedata.normalize("NFKD", text or "")
    return re.sub(r"[^a-z0-9]", "", t.lower())


def approx_contains(text_norm, word_norm, k=None):
    """True when ``word_norm`` occurs in ``text_norm`` with at most ``k`` wrong, missing or extra letters
    (Sellers' algorithm). Short words (< 6 letters) must match exactly."""
    w = word_norm
    if not w:
        return False
    if k is None:
        k = 0 if len(w) < 6 else (1 if len(w) < 10 else 2)
    if k == 0:
        return w in text_norm
    prev = list(range(len(w) + 1))
    for ch in text_norm:
        cur = [0]
        for j in range(1, len(w) + 1):
            cost = 0 if w[j - 1] == ch else 1
            cur.append(min(prev[j - 1] + cost, prev[j] + 1, cur[j - 1] + 1))
        if cur[-1] <= k:
            return True
        prev = cur
    return False


def _segment(token, vocab):
    """Best split of ``token`` into known words (DP, fewest unknown letters, then fewest pieces)."""
    low = token.lower()
    n = len(low)
    best = [(0, 0, [])] + [None] * n          # (unknown letters, pieces, pieces list)
    for i in range(1, n + 1):
        cands = []
        for j in range(max(0, i - 24), i):
            if best[j] is None:
                continue
            piece = low[j:i]
            if piece in vocab and (len(piece) >= MIN_PIECE or piece in SHORT_OK):
                cands.append((best[j][0], best[j][1] + 1, best[j][2] + [(j, i, True)]))
            elif i - j == 1:
                cands.append((best[j][0] + 1, best[j][1] + 1, best[j][2] + [(j, i, False)]))
        best[i] = min(cands) if cands else None
    return best[n]


def respace_token(token, vocab, min_known=0.85):
    if len(token) < 9 or "_" in token or any(c.isdigit() for c in token):
        return token
    seg = _segment(token, vocab)
    if seg is None:
        return token
    unknown, _pieces, parts = seg
    if 1 - unknown / len(token) < min_known:
        return token
    # merge consecutive unknown single letters back into one piece
    out, buf = [], ""
    for a, b, known in parts:
        if known:
            if buf:
                out.append(buf)
                buf = ""
            out.append(token[a:b])
        else:
            buf += token[a:b]
    if buf:
        out.append(buf)
    return " ".join(out)


def respace(text, extra_words=()):
    """Put spaces back into long tokens that are made of known words; other text is unchanged."""
    vocab = WORDS | {norm(w) for w in extra_words if len(norm(w)) >= 3}

    def fix(m):
        return respace_token(m.group(0), vocab)

    return re.sub(r"[A-Za-z]{9,}", fix, text)


def rule_is_clean(sentence, min_words=6, min_known=0.5):
    """A sentence fit to show as a rule: starts like a sentence, mostly letters, mostly known words."""
    s = " ".join((sentence or "").split())
    if len(s) < 25 or not (s[0].isupper() or s[0].isdigit()):
        return False
    letters = sum(c.isalpha() for c in s)
    if letters / len(s) < 0.8:
        return False
    if re.search(r"[^\w\s.,;:()/'\"%+\-]", s):         # stray symbols such as the middle dot
        return False
    words = re.findall(r"[A-Za-z]+", s.lower())
    if len(words) < min_words:
        return False
    known = sum(w in WORDS or len(w) <= 2 for w in words)
    return known / len(words) >= min_known
