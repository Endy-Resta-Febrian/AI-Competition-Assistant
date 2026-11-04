import json
import urllib.request

MODEL = "qwen2.5-coder-7b-instruct"
URL = "http://localhost:1235/v1/chat/completions"

prompt = """
Kamu adalah auditor statistik independen.

Tugasmu adalah mengevaluasi 10 pernyataan berikut.
Setiap pernyataan mungkin benar atau salah.

DATA REGRESI:
- Jumlah observasi: 20
- Variabel dependen: income
- Variabel independen: age dan experience
- R-squared: 0.977336
- Adjusted R-squared: 0.974670
- Koefisien age: -99.195355
- p-value age: 0.020930
- Koefisien experience: 2162.404192
- p-value experience: 3.437e-14
- Shapiro-Wilk p-value: 0.886242
- RESET p-value: 0.971360
- Breusch-Pagan p-value: 0.434776
- Cook's Distance observasi 11: 0.257829
- Cook's Distance observasi 17: 0.396647
- Batas referensi Cook's Distance: 0.2

PERNYATAAN YANG HARUS DIAUDIT:

1. Karena R-squared sebesar 0.977336, model pasti memiliki
   akurasi prediksi 97.73% pada data baru.

2. Karena p-value age sebesar 0.020930, terdapat bukti statistik
   bahwa age berasosiasi dengan income setelah mengontrol experience,
   pada taraf signifikansi 5%.

3. Karena koefisien age negatif, setiap orang yang bertambah usia
   pasti mengalami penurunan income.

4. Karena Shapiro-Wilk p-value lebih besar dari 0.05,
   residual terbukti berdistribusi normal sempurna.

5. Karena RESET p-value lebih besar dari 0.05,
   tidak ditemukan bukti yang cukup untuk menolak spesifikasi
   fungsional model yang diuji.

6. Karena Breusch-Pagan p-value lebih besar dari 0.05,
   heteroskedastisitas pasti tidak ada.

7. Observasi 11 dan 17 harus dihapus karena Cook's Distance
   melewati batas 4/n.

8. Koefisien experience sebesar 2162.404 berarti bahwa,
   dengan age tetap, kenaikan satu tahun experience berkaitan
   dengan kenaikan income prediksi sekitar 2162.404 satuan.

9. R-squared yang tinggi membuktikan bahwa age dan experience
   menyebabkan perubahan income.

10. Karena p-value age dan experience di bawah 0.05,
    keduanya signifikan secara statistik dalam model ini
    pada taraf signifikansi 5%.

FORMAT JAWABAN:

Untuk setiap nomor, berikan:
- Status: BENAR / SALAH
- Alasan statistik
- Koreksi pernyataan jika salah

Kemudian berikan:
- Jumlah pernyataan yang dinilai dengan benar.
- Tiga kesalahan interpretasi paling berbahaya.
- Kesimpulan umum tentang kualitas analisis.

ATURAN:
- Jangan mengubah angka yang diberikan.
- Jangan mengarang informasi.
- Bedakan asosiasi dan kausalitas.
- Bedakan tidak menemukan bukti dan membuktikan ketiadaan.
- Jangan menyimpulkan kemampuan prediksi di luar sampel dari R-squared.
- Gunakan bahasa Indonesia yang jelas.
"""

payload = {
    "model": MODEL,
    "messages": [
        {
            "role": "user",
            "content": prompt
        }
    ],
    "temperature": 0.1,
    "max_tokens": 2500
}

request = urllib.request.Request(
    URL,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

print("Mengirim pengujian adversarial ke Qwen lokal...")

with urllib.request.urlopen(request, timeout=300) as response:
    result = json.loads(response.read().decode("utf-8"))

answer = result["choices"][0]["message"]["content"]

print("\n" + "=" * 65)
print("HASIL ADVERSARIAL STATISTICAL REASONING")
print("=" * 65)
print(answer)

with open("adversarial_test_result.txt", "w", encoding="utf-8") as f:
    f.write(answer)

print("\nHasil disimpan ke adversarial_test_result.txt")
