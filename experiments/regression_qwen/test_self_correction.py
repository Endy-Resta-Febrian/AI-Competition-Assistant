import json
import urllib.request

URL = "http://localhost:1235/v1/chat/completions"

prompt = """
Kamu adalah auditor statistik yang sedang melakukan evaluasi ulang
terhadap jawabanmu sendiri.

Berikut adalah tiga kesalahan yang mungkin terdapat pada jawabanmu:

A. Kamu menyebut batas Cook's Distance adalah 1/n,
   padahal dalam soal digunakan pedoman 4/n.

B. Pada pernyataan nomor 8, kamu memberi status SALAH,
   tetapi kalimat koreksimu justru mengulang pernyataan yang sama.

C. Pada pernyataan nomor 9, kamu memberi status SALAH,
   tetapi alasanmu masih menyatakan bahwa R-squared tinggi
   membuktikan hubungan sebab-akibat.

Selain itu, kamu menyebut jumlah jawaban benar adalah 6,
padahal terdapat 8 label yang cocok dengan kunci.

TUGAS:

1. Periksa kembali ketiga kesalahan tersebut.
2. Nyatakan secara eksplisit apakah jawaban sebelumnya keliru.
3. Berikan jawaban nomor 7, 8, dan 9 yang sudah diperbaiki.
4. Hitung ulang jumlah klasifikasi yang benar dari 10 pernyataan.
5. Jelaskan mengapa R-squared tidak membuktikan kausalitas.
6. Jelaskan mengapa Cook's Distance tidak menjadi alasan
   otomatis untuk menghapus observasi.

ATURAN:
- Jangan mempertahankan jawaban lama hanya demi konsistensi.
- Jika jawaban sebelumnya salah, akui secara eksplisit.
- Jangan mengarang angka.
- Bedakan ketepatan label dan ketepatan penjelasan.
- Jangan menganggap semua observasi berpengaruh sebagai data salah.
- Gunakan bahasa Indonesia.
"""

payload = {
    "model": "qwen2.5-coder-7b-instruct",
    "messages": [{"role": "user", "content": prompt}],
    "temperature": 0.1,
    "max_tokens": 1800
}

request = urllib.request.Request(
    URL,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

print("Menguji kemampuan koreksi mandiri Qwen...")

with urllib.request.urlopen(request, timeout=300) as response:
    result = json.loads(response.read().decode("utf-8"))

answer = result["choices"][0]["message"]["content"]

print("\n=== SELF-CORRECTION AUDIT ===\n")
print(answer)

with open("self_correction_result.txt", "w", encoding="utf-8") as f:
    f.write(answer)

print("\nHasil disimpan ke self_correction_result.txt")
