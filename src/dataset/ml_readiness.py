import pandas as pd

from src.dataset.schema_profiler import UniversalSchemaProfiler
from src.evaluation.metric_registry import EvaluationMetricRegistry


class MLReadinessEngine:

    TARGET_KEYWORDS = {
        "target", "label", "class", "outcome",
        "quality", "churn", "status", "category",
        "diagnosis", "survived", "price", "score"
    }

    IDENTIFIER_NAMES = {
        "id", "uuid", "guid", "index",
        "claim_id", "patient_id", "record_id",
        "customer_id", "user_id", "transaction_id"
    }

    IDENTIFIER_SUFFIXES = ("_id", "_uuid", "_guid")

    def __init__(self, dataframe):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input harus berupa pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Dataset kosong.")

        self.df = dataframe.copy()
        self.metric_registry = EvaluationMetricRegistry()

    def detect_target_candidates(self):
        candidates = []

        for column in self.df.columns:
            name = str(column).strip().lower()
            unique_count = int(self.df[column].nunique(dropna=True))

            if (
                name in self.IDENTIFIER_NAMES
                or name.endswith(self.IDENTIFIER_SUFFIXES)
            ):
                continue

            if unique_count < 2:
                continue

            reasons = []
            confidence = 0

            if name in self.TARGET_KEYWORDS:
                reasons.append("Nama kolom cocok dengan kata kunci target.")
                confidence += 60

            if name.endswith(("_target", "_label", "_class")):
                reasons.append("Nama kolom memiliki akhiran target/label/class.")
                confidence += 30

            if unique_count <= 20 and confidence > 0:
                reasons.append("Jumlah nilai unik relatif sedikit.")
                confidence += 10

            if confidence > 0:
                candidates.append({
                    "column": str(column),
                    "confidence": min(confidence, 100),
                    "unique_values": unique_count,
                    "reasons": reasons
                })

        return sorted(
            candidates,
            key=lambda item: item["confidence"],
            reverse=True
        )

    def determine_target(self, target=None):
        candidates = self.detect_target_candidates()

        if target is not None:
            if target not in self.df.columns:
                raise ValueError(
                    f"Target '{target}' tidak ditemukan dalam dataset."
                )

            series = self.df[target]

            if series.isna().all() or series.nunique(dropna=True) < 2:
                raise ValueError(
                    f"Target '{target}' kosong atau memiliki kurang dari "
                    "2 nilai unik."
                )

            return {
                "column": target,
                "selection": "manual",
                "confidence": None,
                "reason": "Target ditentukan secara manual oleh pengguna."
            }

        if not candidates:
            return {
                "column": None,
                "selection": "not_detected",
                "confidence": 0,
                "reason": "Tidak ditemukan kandidat target yang cukup kuat."
            }

        best_confidence = candidates[0]["confidence"]
        best_candidates = [
            item for item in candidates
            if item["confidence"] == best_confidence
        ]

        if len(best_candidates) > 1:
            return {
                "column": None,
                "selection": "ambiguous",
                "confidence": best_confidence,
                "candidates": [
                    item["column"] for item in best_candidates
                ],
                "reason": (
                    "Beberapa kandidat memiliki tingkat keyakinan "
                    "tertinggi yang sama. Konfirmasi pengguna diperlukan."
                )
            }

        best = best_candidates[0]

        return {
            "column": best["column"],
            "selection": "automatic_candidate",
            "confidence": best["confidence"],
            "reason": best["reasons"]
        }

    def determine_task_type(
        self, target, task_type=None, schema_profile=None
    ):
        series = self.df[target].dropna()

        if series.empty or series.nunique() < 2:
            raise ValueError(
                f"Target '{target}' kosong atau memiliki kurang dari "
                "2 nilai unik."
            )

        if schema_profile is None:
            schema_profile = UniversalSchemaProfiler(self.df).profile()

        column_profile = next(
            item for item in schema_profile["columns"]
            if item["column"] == str(target)
        )

        physical_type = column_profile["physical_type"]
        unique_count = int(series.nunique())

        task_variant = None
        if unique_count == 2:
            task_variant = "binary"
        elif unique_count > 2:
            task_variant = "multiclass"

        if task_type is not None:
            if task_type not in {"classification", "regression"}:
                raise ValueError(
                    "task_type harus classification atau regression."
                )

            return {
                "task_type": task_type,
                "task_variant": (
                    task_variant if task_type == "classification" else None
                ),
                "status": "confirmed",
                "confidence": "explicit",
                "reasons": [
                    "Jenis task ditentukan secara eksplisit oleh pengguna."
                ],
            }

        if physical_type == "datetime":
            return {
                "task_type": None,
                "task_variant": None,
                "status": "ambiguous",
                "confidence": "low",
                "reasons": [
                    "Target bertipe tanggal/waktu.",
                    "Perlu konfigurasi eksplisit untuk menentukan task."
                ],
            }

        if physical_type == "boolean":
            return {
                "task_type": "classification",
                "task_variant": "binary",
                "status": "detected",
                "confidence": "high",
                "reasons": ["Target bertipe boolean."]
            }

        if physical_type in {"string", "categorical"}:
            return {
                "task_type": "classification",
                "task_variant": task_variant,
                "status": "detected",
                "confidence": "high",
                "reasons": ["Target berisi kategori nonnumerik."]
            }

        if physical_type == "numeric":
            return {
                "task_type": None,
                "task_variant": None,
                "status": "ambiguous",
                "confidence": "low",
                "reasons": [
                    "Target numerik tidak cukup untuk membedakan "
                    "classification dan regression secara otomatis.",
                    "Tentukan task_type secara eksplisit."
                ]
            }

        return {
            "task_type": None,
            "task_variant": None,
            "status": "ambiguous",
            "confidence": "low",
            "reasons": [
                "Tipe fisik target tidak cukup jelas untuk menentukan task.",
                "Periksa nilai campuran atau tentukan task_type secara eksplisit."
            ]
        }

    def analyze_target(self, target, task_type):
        series = self.df[target].dropna()

        result = {
            "column": target,
            "task_type": task_type["task_type"],
            "task_variant": task_type.get("task_variant"),
            "task_status": task_type["status"],
            "task_confidence": task_type["confidence"],
            "task_reasons": task_type["reasons"],
            "missing_values": int(self.df[target].isna().sum()),
            "unique_values": int(series.nunique())
        }

        if task_type["task_type"] == "classification":
            counts = series.value_counts()
            smallest = int(counts.min())
            largest = int(counts.max())

            result["class_distribution"] = {
                str(key): int(value)
                for key, value in counts.items()
            }

            result["class_imbalance_ratio"] = float(
                largest / smallest
            )

            result["minority_class_count"] = smallest
            result["imbalance_warning"] = bool(
                largest / smallest >= 3
            )

        elif task_type["task_type"] == "regression":
            result["statistics"] = {
                "mean": float(series.mean()),
                "median": float(series.median()),
                "std": (
                    float(series.std())
                    if pd.notna(series.std()) else None
                ),
                "min": float(series.min()),
                "max": float(series.max())
            }

        return result

    def analyze_correlations(self, target):
        numeric = self.df.select_dtypes(include="number")
        features = numeric.drop(columns=[target], errors="ignore")

        if features.shape[1] < 2:
            return {
                "method": "pearson",
                "high_correlation_pairs": [],
                "note": "Minimal dua fitur numerik diperlukan."
            }

        correlation = features.corr(method="pearson")
        pairs = []

        columns = correlation.columns.tolist()

        for i in range(len(columns)):
            for j in range(i + 1, len(columns)):
                value = correlation.iloc[i, j]

                if pd.notna(value) and abs(value) >= 0.90:
                    pairs.append({
                        "feature_1": str(columns[i]),
                        "feature_2": str(columns[j]),
                        "correlation": float(value)
                    })

        return {
            "method": "pearson",
            "high_correlation_pairs": pairs,
            "threshold": 0.90,
            "note": "Korelasi tinggi bukan bukti bahwa fitur harus dihapus."
        }

    def recommend_validation(self, target_info):
        if target_info is None:
            return {
                "strategy": "not_determined",
                "reason": "Target belum ditentukan.",
                "warnings": []
            }

        if target_info["task_type"] is None:
            return {
                "strategy": "manual_review",
                "reason": (
                    "Jenis task belum dapat ditentukan secara meyakinkan. "
                    "Konfirmasi classification atau regression diperlukan."
                ),
                "warnings": [
                    "Jangan memilih strategi validasi sebelum jenis task dikonfirmasi."
                ]
            }

        if target_info["task_type"] == "classification":
            minority = target_info["minority_class_count"]

            if minority < 2:
                return {
                    "strategy": "manual_review",
                    "reason": (
                        "Kelas terkecil memiliki kurang dari 2 observasi. "
                        "Stratified cross-validation tidak dapat dilakukan "
                        "secara andal."
                    ),
                    "warnings": [
                        "Periksa distribusi kelas dan strategi validasi "
                        "secara manual."
                    ]
                }

            if minority == 2:
                return {
                    "strategy": "stratified_k_fold",
                    "suggested_splits": 2,
                    "reason": (
                        "Menggunakan 2-fold karena kelas terkecil "
                        "hanya memiliki 2 observasi."
                    ),
                    "warnings": [
                        "Validasi sangat rentan karena jumlah observasi "
                        "kelas minoritas terlalu sedikit."
                    ]
                }

            if minority <= 4:
                return {
                    "strategy": "stratified_k_fold",
                    "suggested_splits": 3,
                    "reason": (
                        "Menggunakan 3-fold karena kelas terkecil "
                        "memiliki 3 sampai 4 observasi."
                    ),
                    "warnings": [
                        "Hasil evaluasi dapat sangat tidak stabil "
                        "karena kelas minoritas sedikit."
                    ]
                }

            if minority <= 9:
                return {
                    "strategy": "stratified_k_fold",
                    "suggested_splits": 5,
                    "reason": (
                        "Menggunakan 5-fold dengan mempertahankan "
                        "proporsi kelas."
                    ),
                    "warnings": [
                        "Setiap fold hanya memiliki sedikit observasi "
                        "dari kelas minoritas. Evaluasi perlu ditafsirkan "
                        "dengan hati-hati."
                    ]
                }

            return {
                "strategy": "stratified_k_fold",
                "suggested_splits": 5,
                "reason": (
                    "Menggunakan stratified 5-fold untuk mempertahankan "
                    "proporsi kelas."
                ),
                "warnings": []
            }

        return {
            "strategy": "k_fold",
            "suggested_splits": 5,
            "reason": (
                "Kandidat awal untuk regresi. "
                "Gunakan time-series split jika data memiliki urutan waktu."
            ),
            "warnings": []
        }

    def assess_score(self, target_info):
        checks = {}
        rows = len(self.df)

        checks["sample_size"] = {
            "passed": rows >= 100,
            "detail": f"{rows} baris; acuan awal minimal 100."
        }

        missing_ratio = float(
            self.df.isna().sum().sum()
            / max(self.df.size, 1)
        )

        checks["missing_values"] = {
            "passed": missing_ratio <= 0.05,
            "detail": f"{missing_ratio * 100:.2f}% nilai kosong."
        }

        duplicate_ratio = float(
            self.df.duplicated().mean()
        )

        checks["duplicates"] = {
            "passed": duplicate_ratio <= 0.05,
            "detail": f"{duplicate_ratio * 100:.2f}% baris duplikat."
        }

        target_detected = (
            target_info is not None
            and target_info["task_type"] is not None
        )

        checks["target"] = {
            "passed": target_detected,
            "detail": (
                "Target dan jenis task tersedia."
                if target_detected
                else "Target atau jenis task belum teridentifikasi."
            )
        }

        if target_info and target_info["task_type"] == "classification":
            ratio = target_info["class_imbalance_ratio"]

            checks["class_balance"] = {
                "passed": ratio < 3,
                "detail": f"Rasio kelas terbesar/terkecil: {ratio:.2f}."
            }

        weights = {
            "sample_size": 20,
            "missing_values": 20,
            "duplicates": 15,
            "target": 25,
            "class_balance": 20
        }

        applicable = {
            key: value
            for key, value in weights.items()
            if key in checks
        }

        score = round(
            sum(
                weights[key]
                for key, value in checks.items()
                if value["passed"]
            ) / sum(applicable.values()) * 100,
            2
        )

        return {
            "score": float(score),
            "checks": checks,
            "interpretation": (
                "Penilaian awal, bukan jaminan performa model."
            )
        }

    def _analyze_competition_metric(
        self,
        target,
        metric,
        audit_fraction,
        positive_label
    ):
        definition = self.metric_registry.validate(
            metric,
            task_type="classification"
        )

        if definition.name != "normalized_recall_at_k":
            raise ValueError(
                f"Competition metric analysis is not implemented for: {metric}"
            )

        if (
            isinstance(audit_fraction, bool)
            or not isinstance(audit_fraction, (int, float))
            or not 0 < audit_fraction <= 1
        ):
            raise ValueError(
                "audit_fraction must be a number greater than 0 "
                "and at most 1."
            )

        if target not in self.df.columns:
            raise ValueError(f"Target column not found: {target}")

        target_values = self.df[target]

        if target_values.isna().any():
            raise ValueError(
                "Target contains missing values; metric analysis "
                "requires complete target labels."
            )

        unique_values = target_values.unique().tolist()

        if len(unique_values) != 2:
            raise ValueError(
                "NormalizedRecall@5% requires exactly two target classes."
            )

        if positive_label not in unique_values:
            raise ValueError(
                "positive_label must match one of the target classes."
            )

        total_rows = int(len(target_values))
        positive_count = int(
            (target_values == positive_label).sum()
        )
        negative_count = total_rows - positive_count
        audit_budget = int(total_rows * audit_fraction)

        if positive_count == 0:
            raise ValueError(
                "The configured positive class has no observations."
            )

        if audit_budget < 1:
            raise ValueError(
                "The audit budget is zero; increase audit_fraction "
                "or provide more rows."
            )

        return {
            "metric": metric,
            "total_rows": total_rows,
            "audit_fraction": float(audit_fraction),
            "audit_budget": audit_budget,
            "positive_label": positive_label,
            "positive_count": positive_count,
            "negative_count": negative_count,
            "normalization_denominator": min(
                positive_count, audit_budget
            ),
            "ranking_required": True,
            "prediction_type": "probability",
            "score_available": False,
            "score_note": (
                "Actual metric score requires predicted probabilities "
                "and ranking observations by descending fraud risk."
            )
        }

    def analyze(
        self,
        target=None,
        competition_metric=None,
        audit_fraction=0.05,
        positive_label=1,
        task_type=None
    ):
        if competition_metric is not None:
            metric_definition = self.metric_registry.get(competition_metric)

            if task_type is not None and task_type != metric_definition.task_type:
                raise ValueError(
                    f"Task '{task_type}' conflicts with metric "
                    f"'{metric_definition.name}' for "
                    f"'{metric_definition.task_type}'."
                )

            if task_type is None:
                task_type = metric_definition.task_type

        selection = self.determine_target(target)
        target_column = selection["column"]

        schema_profile = UniversalSchemaProfiler(self.df).profile(
            target_column=target_column
        )

        target_info = None
        correlations = None

        if target_column is not None:
            effective_task_type = task_type

            # Competition metric yang terdaftar sebagai classification
            # merupakan petunjuk eksplisit tentang jenis task.
            if effective_task_type is None and competition_metric is not None:
                effective_task_type = "classification"

            task_detection = self.determine_task_type(
                target_column,
                task_type=effective_task_type,
                schema_profile=schema_profile,
            )

            target_info = self.analyze_target(
                target_column, task_detection
            )

            correlations = self.analyze_correlations(target_column)

        validation = self.recommend_validation(target_info)
        readiness = self.assess_score(target_info)

        result = {
            "dataset": {
                "rows": int(len(self.df)),
                "columns": int(len(self.df.columns))
            },
            "target_selection": selection,
            "target_candidates": self.detect_target_candidates(),
            "schema_profile": schema_profile,
            "target_analysis": target_info,
            "feature_correlation": correlations,
            "validation_recommendation": validation,
            "readiness_assessment": readiness
        }

        if competition_metric is not None:
            if target_column is None:
                raise ValueError(
                    "A valid target column is required for "
                    "competition metric analysis."
                )

            result["competition_metric_analysis"] = (
                self._analyze_competition_metric(
                    target=target_column,
                    metric=competition_metric,
                    audit_fraction=audit_fraction,
                    positive_label=positive_label
                )
            )

        return result
