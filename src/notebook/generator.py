import csv
import json
from pathlib import Path

from src.dataset.csv_reader import detect_delimiter, report_prefix


class NotebookGenerator:
    def __init__(self, output_dir="reports/notebooks"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _markdown_cell(source):
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": source.splitlines(keepends=True)
        }

    @staticmethod
    def _code_cell(source):
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": source.splitlines(keepends=True)
        }

    @staticmethod
    def _load_eda_report(report_path):
        if not report_path.exists():
            return None

        try:
            with report_path.open(encoding="utf-8") as file:
                report = json.load(file)
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Laporan EDA tidak dapat dibaca: {report_path}"
            ) from error

        if not isinstance(report, dict):
            raise ValueError("Format laporan EDA harus berupa JSON object.")

        return report

    @staticmethod
    def _validate_eda_report(report, columns, target, dataset_path):
        if report is None:
            return

        dataset_info = report.get("dataset", {})
        report_columns = dataset_info.get("column_names")

        if report_columns is not None and list(report_columns) != list(columns):
            raise ValueError(
                "Kolom pada laporan EDA tidak cocok dengan dataset."
            )

        if dataset_info.get("columns") not in (None, len(columns)):
            raise ValueError(
                "Jumlah kolom laporan EDA tidak cocok dengan dataset."
            )

        if dataset_info.get("rows") is not None:
            with dataset_path.open(
                "r", encoding="utf-8-sig", newline=""
            ) as file:
                row_count = max(sum(1 for _ in csv.reader(
                    file, delimiter=detect_delimiter(dataset_path)
                )) - 1, 0)

            if dataset_info["rows"] != row_count:
                raise ValueError(
                    "Jumlah baris laporan EDA tidak cocok dengan dataset."
                )

        target_info = (
            report.get("target_analysis")
            or report.get("regression_target_analysis")
            or report.get("classification_target_analysis")
            or {}
        )
        report_target = target_info.get("target")

        if (
            target is not None
            and target_info.get("available")
            and report_target is not None
            and report_target != target
        ):
            raise ValueError(
                f"Target laporan EDA adalah '{report_target}', "
                f"sedangkan target notebook adalah '{target}'."
            )

    @staticmethod
    def _resolve_visualization_paths(report, report_path):
        if report is None:
            return report

        result = json.loads(json.dumps(report))
        visualizations = result.get("visualizations", {})

        report_path = Path(report_path).expanduser().resolve()

        # Cari file gambar dari direktori kerja dan seluruh induk laporan.
        search_roots = [Path.cwd().resolve(), *report_path.parents]
        unique_roots = list(dict.fromkeys(search_roots))

        def resolve_one(value):
            if not isinstance(value, str):
                return value

            path = Path(value).expanduser()

            if path.is_absolute():
                return str(path.resolve())

            for root in unique_roots:
                candidate = (root / path).resolve()
                if candidate.is_file():
                    return str(candidate)

            # Simpan lokasi kandidat yang paling masuk akal jika file belum ada.
            return str((report_path.parent.parent / path).resolve())

        for key, value in list(visualizations.items()):
            if isinstance(value, str):
                visualizations[key] = resolve_one(value)
            elif isinstance(value, list):
                visualizations[key] = [
                    resolve_one(item) for item in value
                ]

        return result

    def _build_eda_cells(self, report):
        if report is None:
            return []

        report_literal = json.dumps(
            report, ensure_ascii=False
        )

        return [
            self._markdown_cell(
                "## 7. EDA Pipeline Results\n\n"
                "Bagian ini menampilkan statistik dan analisis "
                "yang dihasilkan oleh EDA Pipeline proyek."
            ),
            self._code_cell(
                "EDA_RESULTS = json.loads("
                + repr(report_literal)
                + ")\n"
                "\n"
                "print('Dataset summary:')\n"
                "display(pd.Series(EDA_RESULTS.get('dataset', {})))\n"
                "\n"
                "print('Descriptive statistics:')\n"
                "numeric_stats = []\n"
                "for feature, details in EDA_RESULTS.get(\n"
                "    'descriptive_statistics', {}\n"
                ").get('numeric', {}).items():\n"
                "    row = {\n"
                "        'feature': feature,\n"
                "        'count': details.get('count'),\n"
                "        'missing': details.get('missing'),\n"
                "        'unique': details.get('unique')\n"
                "    }\n"
                "    row.update(details.get('statistics', {}))\n"
                "    numeric_stats.append(row)\n"
                "\n"
                "if numeric_stats:\n"
                "    display(pd.DataFrame(numeric_stats).set_index('feature'))\n"
                "\n"
                "print('Distribution analysis:')\n"
                "distribution_rows = []\n"
                "for feature, details in EDA_RESULTS.get(\n"
                "    'distribution_analysis', {}\n"
                ").get('numeric', {}).items():\n"
                "    row = {\n"
                "        'feature': feature,\n"
                "        'count': details.get('count'),\n"
                "        'skewness': details.get('skewness'),\n"
                "        'kurtosis': details.get('kurtosis')\n"
                "    }\n"
                "    for name, result in details.get('normality', {}).items():\n"
                "        row[f'{name}_p_value'] = result.get('p_value')\n"
                "        row[f'{name}_is_normal'] = result.get('is_normal')\n"
                "    distribution_rows.append(row)\n"
                "\n"
                "if distribution_rows:\n"
                "    display(pd.DataFrame(distribution_rows).set_index('feature'))\n"
                "\n"
                "print('Target analysis:')\n"
                "target_analysis = EDA_RESULTS.get('target_analysis')\n"
                "if target_analysis and target_analysis.get('available'):\n"
                "    details = target_analysis.get('details', {})\n"
                "    if target_analysis.get('task_type') == 'classification':\n"
                "        display(pd.Series(details.get('class_distribution', {})))\n"
                "    else:\n"
                "        display(pd.Series(details.get('statistics', {})))\n"
                "        display(pd.Series(details.get('outlier_analysis', {})))\n"
                "        correlations = details.get('feature_correlations', {})\n"
                "        if correlations:\n"
                "            display(pd.DataFrame.from_dict(correlations, orient='index'))\n"
                "else:\n"
                "    warning = target_analysis.get('warning') if target_analysis else None\n"
                "    print(warning or 'Analisis target tidak tersedia.')"
            ),
            self._markdown_cell(
                "## 8. EDA Visualizations\n\n"
                "Visualisasi berasal dari laporan EDA yang telah "
                "divalidasi terhadap dataset."
            ),
            self._code_cell(
                "from pathlib import Path\n"
                "from IPython.display import Image\n"
                "\n"
                "EDA_VISUALIZATIONS = EDA_RESULTS.get('visualizations', {})\n"
                "visualization_groups = [\n"
                "    ('Histograms', EDA_VISUALIZATIONS.get('histograms', [])),\n"
                "    ('Boxplots', EDA_VISUALIZATIONS.get('boxplots', [])),\n"
                "    ('Correlation Heatmap', [EDA_VISUALIZATIONS.get('correlation_heatmap')]),\n"
                "    ('Target Distribution', [EDA_VISUALIZATIONS.get('target_distribution')]),\n"
                "    ('Target Relationships', EDA_VISUALIZATIONS.get('target_relationships', [])),\n"
                "    ('Categories', EDA_VISUALIZATIONS.get('categories', [])),\n"
                "    ('Class Relationships', EDA_VISUALIZATIONS.get('class_relationships', []))\n"
                "]\n"
                "\n"
                "displayed_count = 0\n"
                "for group_name, image_paths in visualization_groups:\n"
                "    valid_paths = [path for path in image_paths if path]\n"
                "    if not valid_paths:\n"
                "        continue\n"
                "    print(f'\\n{group_name}:')\n"
                "    for image_path in valid_paths:\n"
                "        path = Path(image_path)\n"
                "        if path.is_file():\n"
                "            display(Image(filename=str(path)))\n"
                "            displayed_count += 1\n"
                "        else:\n"
                "            print(f'File tidak ditemukan: {path}')\n"
                "print(f'\\nTotal visualisasi ditampilkan: {displayed_count}')"
            )
        ]

    def generate(self, csv_path, target=None, eda_report_path=None):
        dataset_path = Path(csv_path).expanduser().resolve()

        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset tidak ditemukan: {dataset_path}"
            )

        if not dataset_path.is_file():
            raise ValueError("Path dataset harus berupa file.")

        if dataset_path.suffix.lower() != ".csv":
            raise ValueError(
                "Notebook Generator saat ini hanya mendukung CSV."
            )

        delimiter = detect_delimiter(dataset_path)

        with dataset_path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as file:
            reader = csv.reader(file, delimiter=delimiter)
            columns = next(reader, None)

        if not columns:
            raise ValueError(
                "Dataset CSV kosong atau tidak memiliki header."
            )

        if target is not None and target not in columns:
            raise ValueError(
                f"Target '{target}' tidak ditemukan. "
                f"Kolom tersedia: {columns}"
            )

        if eda_report_path is None:
            reports = Path("reports/eda")
            report_path = (
                reports / f"{report_prefix(dataset_path)}_eda_report.json"
            ).resolve()
            if not report_path.is_file():
                # Reports made before the name included the folder.
                report_path = (
                    reports / f"{dataset_path.stem}_eda_report.json"
                ).resolve()
        else:
            report_path = Path(eda_report_path).expanduser().resolve()

        eda_report = self._load_eda_report(report_path)

        self._validate_eda_report(
            eda_report, columns, target, dataset_path
        )

        eda_report = self._resolve_visualization_paths(
            eda_report, report_path
        )

        dataset_literal = json.dumps(
            str(dataset_path), ensure_ascii=False
        )
        separator_argument = (
            "" if delimiter == "," else f", sep={delimiter!r}"
        )
        target_literal = json.dumps(target, ensure_ascii=False)

        cells = [
            self._markdown_cell(
                "# Machine Learning Competition Notebook\n\n"
                f"**Dataset:** `{dataset_path.name}`\n\n"
                f"**Target:** `{target if target else 'Belum ditentukan'}`\n\n"
                "Notebook ini dibuat oleh AI Competition Assistant. "
                "Jalankan dari direktori utama proyek."
            ),
            self._markdown_cell("## 1. Import Libraries"),
            self._code_cell(
                "import json\n"
                "import warnings\n"
                "import numpy as np\n"
                "import pandas as pd\n"
                "import matplotlib.pyplot as plt\n"
                "import seaborn as sns\n"
                "from IPython.display import display\n"
                "\n"
                "from src.cleaning.preprocessing import RegressionPreprocessor\n"
                "from src.evaluation.model_selection import RegressionModelSelector\n"
                "from src.evaluation.final_evaluation import RegressionFinalEvaluator\n"
                "\n"
                "pd.set_option('display.max_columns', None)\n"
                "sns.set_theme(style='whitegrid')\n"
                "warnings.filterwarnings('default')"
            ),
            self._markdown_cell("## 2. Load Dataset"),
            self._code_cell(
                f"DATASET_PATH = {dataset_literal}\n"
                f"TARGET = {target_literal}\n"
                f"df = pd.read_csv(DATASET_PATH{separator_argument})\n"
                "print('Dataset loaded:', df.shape)\n"
                "display(df.head())"
            ),
            self._markdown_cell("## 3. Dataset Overview"),
            self._code_cell(
                "print('Dataset shape:', df.shape)\n"
                "print('\\nData types:')\n"
                "display(df.dtypes)\n"
                "print('\\nDataset information:')\n"
                "df.info()\n"
                "print('\\nSample rows:')\n"
                "display(df.head(10))"
            ),
            self._markdown_cell("## 4. Data Quality"),
            self._code_cell(
                "quality_report = pd.DataFrame({\n"
                "    'dtype': df.dtypes.astype(str),\n"
                "    'missing_count': df.isna().sum(),\n"
                "    'missing_percentage': df.isna().mean() * 100,\n"
                "    'unique_values': df.nunique(dropna=True)\n"
                "})\n"
                "display(quality_report)\n"
                "print('Duplicate rows:', df.duplicated().sum())\n"
                "print('Completely empty columns:', df.columns[df.isna().all()].tolist())"
            ),
            self._markdown_cell("## 5. Exploratory Data Analysis"),
            self._code_cell(
                "numeric_columns = df.select_dtypes(include='number').columns.tolist()\n"
                "categorical_columns = df.select_dtypes(\n"
                "    include=['object', 'category', 'bool', 'string']\n"
                ").columns.tolist()\n"
                "\n"
                "if numeric_columns:\n"
                "    display(df[numeric_columns].describe().T)\n"
                "    df[numeric_columns].hist(figsize=(14, 10), bins=25)\n"
                "    plt.tight_layout()\n"
                "    plt.show()\n"
                "else:\n"
                "    print('Tidak ada kolom numerik.')\n"
                "\n"
                "for column in categorical_columns:\n"
                "    print(f'\\nDistribusi kategori: {column}')\n"
                "    display(df[column].value_counts(dropna=False).head(20))"
            ),
            self._code_cell(
                "if len(numeric_columns) >= 2:\n"
                "    plt.figure(figsize=(10, 8))\n"
                "    sns.heatmap(\n"
                "        df[numeric_columns].corr(), annot=True,\n"
                "        cmap='coolwarm', fmt='.2f'\n"
                "    )\n"
                "    plt.title('Numeric Feature Correlation')\n"
                "    plt.tight_layout()\n"
                "    plt.show()\n"
                "else:\n"
                "    print('Kolom numerik belum cukup untuk correlation heatmap.')"
            ),
            self._markdown_cell("## 6. Target Analysis"),
            self._code_cell(
                "if TARGET is not None:\n"
                "    print('Target:', TARGET)\n"
                "    display(df[TARGET].describe())\n"
                "    print('Missing target values:', df[TARGET].isna().sum())\n"
                "    if pd.api.types.is_numeric_dtype(df[TARGET]):\n"
                "        fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n"
                "        sns.histplot(df[TARGET].dropna(), kde=True, ax=axes[0])\n"
                "        sns.boxplot(x=df[TARGET], ax=axes[1])\n"
                "        axes[0].set_title('Target Distribution')\n"
                "        axes[1].set_title('Target Boxplot')\n"
                "        plt.tight_layout()\n"
                "        plt.show()\n"
                "else:\n"
                "    print('Target belum ditentukan. Tahap ML akan dilewati.')"
            )
        ]

        cells.extend(self._build_eda_cells(eda_report))

        next_section = 9 if eda_report is not None else 7

        cells.extend([
            self._markdown_cell(
                f"## {next_section}. Preprocessing\n\n"
                "Pembagian data menggunakan RegressionPreprocessor. "
                "Preprocessor di-fit pada training set untuk mencegah "
                "data leakage."
            ),
            self._code_cell(
                "preprocessing_result = None\n"
                "if TARGET is not None:\n"
                "    preprocessing_result = RegressionPreprocessor().prepare(df, TARGET)\n"
                "    print('Training samples:', len(preprocessing_result.X_train))\n"
                "    print('Validation samples:', len(preprocessing_result.X_validation))\n"
                "    print('Test samples:', len(preprocessing_result.X_test))\n"
                "    print('Numeric features:', preprocessing_result.numeric_features)\n"
                "    print('Categorical features:', preprocessing_result.categorical_features)\n"
                "    print('Dropped invalid target rows:', preprocessing_result.dropped_target_rows)\n"
                "    print('Transformed feature count:', preprocessing_result.X_train.shape[1])\n"
                "else:\n"
                "    print('Preprocessing regresi dilewati karena target belum ditentukan.')"
            ),
            self._markdown_cell(
                f"## {next_section + 1}. Cross Validation and Model Selection\n\n"
                "Model dipilih menggunakan mean CV RMSE, standar deviasi "
                "CV RMSE, dan validation RMSE. Test set tidak digunakan "
                "dalam proses pemilihan."
            ),
            self._code_cell(
                "selection_result = None\n"
                "if preprocessing_result is not None:\n"
                "    selector = RegressionModelSelector(n_splits=5, random_state=42)\n"
                "    selection_result = selector.select(preprocessing_result)\n"
                "    print('Cross-validation fold results:')\n"
                "    display(selection_result.cross_validation_result.fold_results)\n"
                "    print('Cross-validation summary:')\n"
                "    display(selection_result.cross_validation_result.summary_table)\n"
                "    print('Validation comparison and selection:')\n"
                "    display(selection_result.selection_table)\n"
                "    print('Selected model:', selection_result.selected_model_name)\n"
                "    if selection_result.failed_models:\n"
                "        print('Failed models:', selection_result.failed_models)\n"
                "        display(pd.Series(selection_result.errors))\n"
                "else:\n"
                "    print('Model selection dilewati.')"
            ),
            self._markdown_cell(
                f"## {next_section + 2}. Final Evaluation\n\n"
                "Model terpilih dilatih ulang menggunakan gabungan "
                "training dan validation set. Test set hanya digunakan "
                "untuk evaluasi akhir."
            ),
            self._code_cell(
                "final_result = None\n"
                "if selection_result is not None:\n"
                "    final_result = RegressionFinalEvaluator().evaluate(\n"
                "        selection_result, preprocessing_result\n"
                "    )\n"
                "    print('Final model:', final_result.selected_model_name)\n"
                "    print('Training samples:', final_result.training_samples)\n"
                "    print('Test samples:', final_result.test_samples)\n"
                "    print('Test metrics:')\n"
                "    display(pd.Series(final_result.metrics))\n"
                "else:\n"
                "    print('Final evaluation dilewati.')"
            ),
            self._markdown_cell(
                f"## {next_section + 3}. Prediction and Residual Analysis"
            ),
            self._code_cell(
                "if final_result is not None:\n"
                "    prediction_table = pd.DataFrame({\n"
                "        'actual': preprocessing_result.y_test,\n"
                "        'predicted': final_result.predictions\n"
                "    })\n"
                "    prediction_table['residual'] = (\n"
                "        prediction_table['actual'] - prediction_table['predicted']\n"
                "    )\n"
                "    display(prediction_table)\n"
                "\n"
                "    fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n"
                "    axes[0].scatter(\n"
                "        prediction_table['actual'], prediction_table['predicted']\n"
                "    )\n"
                "    lower = min(\n"
                "        prediction_table['actual'].min(),\n"
                "        prediction_table['predicted'].min()\n"
                "    )\n"
                "    upper = max(\n"
                "        prediction_table['actual'].max(),\n"
                "        prediction_table['predicted'].max()\n"
                "    )\n"
                "    axes[0].plot([lower, upper], [lower, upper], linestyle='--')\n"
                "    axes[0].set_title('Actual vs Predicted')\n"
                "    axes[0].set_xlabel('Actual')\n"
                "    axes[0].set_ylabel('Predicted')\n"
                "\n"
                "    axes[1].scatter(\n"
                "        prediction_table['predicted'], prediction_table['residual']\n"
                "    )\n"
                "    axes[1].axhline(0, linestyle='--')\n"
                "    axes[1].set_title('Residuals vs Predicted')\n"
                "    axes[1].set_xlabel('Predicted')\n"
                "    axes[1].set_ylabel('Residual')\n"
                "    plt.tight_layout()\n"
                "    plt.show()\n"
                "else:\n"
                "    print('Analisis prediksi dilewati.')"
            ),
            self._markdown_cell(
                f"## {next_section + 4}. Conclusion and Limitations\n\n"
                "- Interpretasikan metrik test sesuai konteks masalah.\n"
                "- Periksa residual dan kemungkinan pola kesalahan.\n"
                "- Dataset kecil dapat menghasilkan estimasi performa yang tidak stabil.\n"
                "- Hasil CV dan test bukan jaminan performa pada data kompetisi.\n"
                "- Hyperparameter tuning belum dilakukan oleh pipeline saat ini."
            ),
            self._code_cell(
                "if final_result is not None:\n"
                "    print('Selected model:', final_result.selected_model_name)\n"
                "    print('Test sample count:', final_result.test_samples)\n"
                "    print('Test RMSE:', final_result.metrics.get('rmse'))\n"
                "    if final_result.test_samples < 30:\n"
                "        print('WARNING: Test set kecil; metrik memiliki ketidakpastian tinggi.')\n"
                "    if final_result.test_samples <= final_result.feature_count + 1:\n"
                "        print('Adjusted R-squared tidak tersedia atau tidak stabil untuk ukuran test ini.')"
            )
        ])

        notebook = {
            "cells": cells,
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3"
                },
                "language_info": {
                    "name": "python"
                }
            },
            "nbformat": 4,
            "nbformat_minor": 5
        }

        output_path = (
            self.output_dir / f"{dataset_path.stem}_ml_notebook.ipynb"
        )

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(notebook, file, indent=2, ensure_ascii=False)

        return {
            "success": True,
            "notebook_path": str(output_path),
            "cell_count": len(cells),
            "target": target,
            "eda_integrated": eda_report is not None
        }
