import pandas as pd


class MLReadinessEngine:

    TARGET_KEYWORDS = {
        "target", "label", "class", "outcome",
        "quality", "churn", "status", "category",
        "diagnosis", "survived", "price", "score"
    }

    def __init__(self, dataframe):
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input harus berupa pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Dataset kosong.")

        self.df = dataframe.copy()

    def detect_target_candidates(self):
        candidates = []

        for column in self.df.columns:
            name = str(column).strip().lower()
            unique_count = int(self.df[column].nunique(dropna=True))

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

            if unique_count <= 20:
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

            if self.df[target].nunique(dropna=True) < 2:
                raise ValueError(
                    f"Target '{target}' memiliki kurang dari 2 nilai unik."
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

        best = candidates[0]

        return {
            "column": best["column"],
            "selection": "automatic_candidate",
            "confidence": best["confidence"],
            "reason": best["reasons"]
        }

    def determine_task_type(self, target):
        series = self.df[target].dropna()
        unique_count = int(series.nunique())

        if not pd.api.types.is_numeric_dtype(series):
            return "classification"

        if (
            pd.api.types.is_integer_dtype(series)
            and 2 <= unique_count <= 20
        ):
            return "classification"

        return "regression"

    def analyze_target(self, target, task_type):
        series = self.df[target].dropna()

        result = {
            "column": target,
            "task_type": task_type,
            "missing_values": int(self.df[target].isna().sum()),
            "unique_values": int(series.nunique())
        }

        if task_type == "classification":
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

        else:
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

        checks["target"] = {
            "passed": target_info is not None,
            "detail": (
                "Target tersedia."
                if target_info else "Target belum teridentifikasi."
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
                applicable[key]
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

    def analyze(self, target=None):
        selection = self.determine_target(target)
        target_column = selection["column"]

        target_info = None
        correlations = None

        if target_column is not None:
            task_type = self.determine_task_type(target_column)
            target_info = self.analyze_target(
                target_column, task_type
            )
            correlations = self.analyze_correlations(target_column)

        validation = self.recommend_validation(target_info)
        readiness = self.assess_score(target_info)

        return {
            "dataset": {
                "rows": int(len(self.df)),
                "columns": int(len(self.df.columns))
            },
            "target_selection": selection,
            "target_candidates": self.detect_target_candidates(),
            "target_analysis": target_info,
            "feature_correlation": correlations,
            "validation_recommendation": validation,
            "readiness_assessment": readiness
        }
