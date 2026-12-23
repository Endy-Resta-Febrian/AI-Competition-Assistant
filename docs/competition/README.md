# Alur kompetisi umum (`UniversalCompetitionWorkflow`)

Alur ini membaca satu spesifikasi JSON (`CompetitionSpec`), memeriksa data,
melatih beberapa model, memilih yang terbaik di data validasi, mengevaluasinya
sekali di data holdout, lalu menulis submission. Yang didukung: regresi,
klasifikasi biner, dan klasifikasi multikelas (tiga kelas atau lebih).

```python
from src.competition.universal_workflow import UniversalCompetitionWorkflow

result = UniversalCompetitionWorkflow("config/competitions/lomba.json").run()
print(result.status, result.submission_path, result.errors)
```

## Biner atau multikelas

| | Biner | Multikelas |
|---|---|---|
| `metadata.positive_label` | wajib | jangan diisi |
| `audit_fraction` | wajib | tidak dipakai |
| Metrik | `roc_auc`, `average_precision`, `log_loss`, `brier_score`, `precision/recall/lift_at_k`, `normalized_recall_at_k` | `macro_f1`, `accuracy`, `micro_f1`, `weighted_f1`, `log_loss` |
| Isi submission | probabilitas kelas positif | kelas hasil prediksi, atau satu kolom probabilitas per kelas untuk `log_loss` |

Jenisnya ditentukan dari metrik dan `positive_label`. Untuk menyatakannya secara
eksplisit, isi `metadata.classification_type` dengan `"binary"` atau
`"multiclass"`.

## Contoh multikelas

```json
{
  "name": "Lomba tiga kelas",
  "task_type": "classification",
  "target_column": "label",
  "id_column": "id",
  "evaluation_metric": "macro_f1",
  "prediction_column": "label",
  "dataset": {
    "train_path": "data/train.csv",
    "test_path": "data/test.csv",
    "sample_submission_path": "data/sample_submission.csv",
    "id_column": "id",
    "target_column": "label"
  },
  "metadata": {}
}
```

Untuk `log_loss`, kosongkan `prediction_column`. Nama kolom probabilitas di
sample submission harus sama dengan nama kelas. Kalau berbeda, petakan:

```json
"metadata": {"class_columns": {"0": "prob_0", "1": "prob_1", "2": "prob_2"}}
```

Kolom yang tidak cocok ditolak sebelum pelatihan dimulai.
