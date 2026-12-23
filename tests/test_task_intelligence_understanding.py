"""Phase 19: context reading, task interpretation with a (fake) small model, pipeline, CLI, agent tools, /task."""

import contextlib
import inspect
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.agent.task_tools import TASK_TOOL_NAMES, register_task_tools
from src.agent.tools import ToolRegistry, create_default_tool_registry
from src.competition.spec import CompetitionSpec
from src.orchestrator.app import CompetitionAssistant
from src.orchestrator.help_text import HELP_TEXT
from src.task_intelligence import context as ctx
from src.task_intelligence.cli import main as task_main
from src.task_intelligence.interpret import (StepError, ask, data_evidence, interpret_task, needs_review,
                                             normalize_policy_value, parse_json_object, relevant_context)
from src.task_intelligence.pipeline import understand_task
from src.task_intelligence.schema import build_data_map
from tests.test_task_intelligence_schema import make_competition

CONTEXT = """# Description
Build a classification model for the delivery status of each order. For every order_id in
test/orders.csv predict one status.

| class | meaning |
| normal | delivered |
| late | delayed |
| lost | lost and claimed |

# Evaluation
Submissions are scored with Macro F1-score over the three classes.

# Rules
LLM and AutoML must not be used to produce predictions. External data is not allowed.
"""

OCR_TEXT = "Evaluation\nSubmissiondinilaidenganMacroF1-score\nUntuksetiaporder_idpadasample_submission.csv,prediksikanstatus"


class GoodModel:
    """Behaves like a well-instructed 7B model: right answers, sometimes wrapped in prose or fences."""

    def __init__(self):
        self.prompts = []

    def chat_messages(self, messages):
        p = messages[-1]["content"]
        self.prompts.append(messages)
        if "what kind of task" in p:
            return '```json\n{"task_type": "multiclass_classification", "evidence": "three classes"}\n```'
        if "which column must be predicted" in p:
            return 'Here it is: {"target_column": "status", "id_column": "order_id", "evidence": "predict one status"}'
        if "which metric" in p:
            return '{"metric": "macro_f1", "direction": "maximize", "evidence": "Macro F1-score"}'
        if "prediction column" in p:
            return '{"prediction_kind": "label"}'
        return json.dumps({
            "policies": {"llm_for_predictions": "PROHIBITED", "automl": "prohibited", "external_data": "PROHIBITED",
                         "pretrained_models": "UNKNOWN", "manual_labeling": "UNKNOWN"},
            "proof": {"llm_for_predictions": "LLM and AutoML must not be used to produce predictions",
                      "automl": "LLM and AutoML must not be used", "external_data": "External data is not allowed"},
            "rules": ["No LLM or AutoML for predictions"]})


class OverconfidentRulesModel(GoodModel):
    """Says manual labeling is ALLOWED and invents a rule, both without support in the text."""

    def chat_messages(self, messages):
        if "what do the rules say" in messages[-1]["content"]:
            return json.dumps({
                "policies": {"llm_for_predictions": "PROHIBITED", "automl": "PROHIBITED", "external_data": "ALLOWED",
                             "pretrained_models": "RESTRICTED", "manual_labeling": "ALLOWED"},
                "proof": {"llm_for_predictions": "LLM and AutoML must not be used to produce predictions",
                          "automl": "made up quote that is not in the text at all"},
                "rules": ["Teams must submit a video of their screen", "No LLM or AutoML for predictions"]})
        return super().chat_messages(messages)


RULES_TEXT = """# Batas penggunaan metode dan model
Prediksi wajib dihasilkan oleh model.Mengisi label secara manual, melakukan hardcoding,atau mengirim prediksi yang tidak dihasilkan
model dilarang
LLM,AutoML,dan Al generatif tidak boleh digunakan untuk menghasilkan prediksi atau konten keluaran yang menjadi bagian dari
submission.
Tabular Foundation Model, misalnya TabPFN, hanya dapat digunakan jika bobotnya tersedia untuk publik.
"""


class BadValueModel(GoodModel):
    """One policy value is unusable (a list); the others are fine and carry proof."""

    def chat_messages(self, messages):
        if "what do the rules say" in messages[-1]["content"]:
            return json.dumps({
                "policies": {"llm_for_predictions": "Not allowed", "automl": "dilarang", "external_data": None,
                             "pretrained_models": ["restricted", "allowed"], "manual_labeling": "PROHIBITED"},
                "proof": {"llm_for_predictions": "LLM,AutoML,dan Al generatif tidak boleh digunakan",
                          "automl": "LLM,AutoML,dan Al generatif tidak boleh digunakan",
                          "manual_labeling": "Mengisi label secara manual, melakukan hardcoding"},
                "rules": "not a list"})
        return super().chat_messages(messages)


class NoJsonRulesModel(GoodModel):
    def chat_messages(self, messages):
        if any("what do the rules say" in m["content"] for m in messages):     # also on the retry
            return "I cannot answer that."
        return super().chat_messages(messages)


class WrongModel:
    """Confident and wrong: regression, a column that is not offered, a metric against the text."""

    def chat_messages(self, messages):
        return '{"task_type": "regression", "target_column": "weight", "id_column": "order_id", "metric": "rmse", ' \
               '"direction": "minimize", "prediction_kind": "value", "policies": "none"}'


class FixedOnRetryModel:
    def __init__(self):
        self.calls = 0

    def chat_messages(self, messages):
        self.calls += 1
        if self.calls == 1:
            return "The answer is multiclass."
        return '{"task_type": "multiclass_classification"}'


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="aica_p19u_")
        cls.tmp = Path(cls._tmp)
        cls.root = make_competition(cls.tmp / "comp")
        cls.ctx_file = cls.tmp / "context.md"
        cls.ctx_file.write_text(CONTEXT, encoding="utf-8")
        cls.dm = build_data_map(cls.root, sample_rows=1000)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)


class ContextTests(Base):
    def test_read_text_and_sections(self):
        doc = ctx.read_context(self.ctx_file)
        self.assertEqual(doc.method, "text")
        titles = [t for t, _ in ctx.split_sections(doc.text)]
        self.assertEqual(titles, ["Description", "Evaluation", "Rules"])

    def test_long_section_is_cut(self):
        parts = ctx.split_sections("# A\n" + "word " * 1000, max_chars=500)
        self.assertGreater(len(parts), 5)
        self.assertTrue(all(len(b) <= 500 for _, b in parts))

    def test_metrics(self):
        self.assertEqual([m["metric"] for m in ctx.detect_metrics(CONTEXT)], ["macro_f1"])
        self.assertEqual([m["metric"] for m in ctx.detect_metrics(OCR_TEXT)], ["macro_f1"])
        self.assertEqual([m["metric"] for m in ctx.detect_metrics("scored by RMSLE")], ["rmsle"])
        self.assertEqual([m["metric"] for m in ctx.detect_metrics("ROC AUC and log loss")], ["roc_auc", "log_loss"])
        self.assertEqual(ctx.detect_metrics("no metric here"), [])

    def test_facts_from_clean_and_ocr_text(self):
        facts = ctx.extract_facts(CONTEXT, self.dm, ["normal", "late", "lost"])
        self.assertIn("order_id", facts["columns"])
        self.assertEqual(facts["id_candidates"], ["order_id"])
        self.assertEqual(facts["target_values"], ["late", "lost", "normal"])
        self.assertIn("orders", facts["tables"])
        ocr = ctx.extract_facts(OCR_TEXT, self.dm)
        self.assertEqual(ocr["id_candidates"], ["order_id"])
        self.assertIn("sample_submission.csv", ocr["files"])

    def test_image_without_ocr_asks_for_text(self):
        img = self.tmp / "page.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n")
        with mock.patch.object(ctx, "ocr_available", return_value=False):
            doc = ctx.read_context(img)
        self.assertEqual(doc.missing_pages, [1])
        self.assertIn("paste the text", doc.warnings[0])

    def test_pdf_page_without_text_is_reported(self):
        class Page:
            def __init__(self, t):
                self.t = t

            def extract_text(self):
                return self.t

        class Reader:
            def __init__(self, _):
                self.pages = [Page("Evaluation: macro F1 for each order_id in the test set"), Page("")]

        fake = mock.MagicMock(PdfReader=Reader)
        pdf = self.tmp / "ctx.pdf"
        pdf.write_bytes(b"%PDF-1.4")
        with mock.patch.dict("sys.modules", {"pypdf": fake}), \
                mock.patch.object(ctx, "find_spec", side_effect=lambda n: object() if n == "pypdf" else None):
            doc = ctx.read_context(pdf)
        self.assertEqual(doc.pages, 2)
        self.assertEqual(doc.missing_pages, [2])
        self.assertIn("macro F1", doc.text)
        self.assertTrue(any("rapidocr" in w for w in doc.warnings))

    def test_unsupported_and_missing(self):
        bad = self.tmp / "x.docx"
        bad.write_text("x")
        with self.assertRaises(ValueError):
            ctx.read_context(bad)
        with self.assertRaises(FileNotFoundError):
            ctx.read_context(self.tmp / "nope.md")


class ParsingTests(unittest.TestCase):
    def test_parse_json_object(self):
        self.assertEqual(parse_json_object('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(parse_json_object('text {"a": "x}y", "b": {"c": 2}} more {"z": 1}'),
                         {"a": "x}y", "b": {"c": 2}})
        for bad in ("no json", '{"a": 1', "{'a': 1}", None):
            with self.assertRaises(StepError):
                parse_json_object(bad)

    def test_ask_retries_with_the_error(self):
        model = FixedOnRetryModel()
        value, attempts, errors = ask(model, "q", lambda o: o["task_type"])
        self.assertEqual((value, attempts), ("multiclass_classification", 2))
        self.assertIn("no JSON object", errors[0])

    def test_ask_gives_up(self):
        with self.assertRaises(StepError):
            ask(WrongModel(), "q", lambda o: (_ for _ in ()).throw(StepError("nope")))

    def test_relevant_context_is_bounded(self):
        sections = [("A", "metric macro f1 " * 50), ("B", "nothing"), ("C", "metric")]
        text = relevant_context(sections, ["metric"], limit=300)
        self.assertLessEqual(len(text), 300)
        self.assertTrue(text.startswith("[A]"))


class InterpretTests(Base):
    def test_data_evidence(self):
        ev = data_evidence(self.dm, ["normal", "late", "lost"], ["normal", "late"])
        self.assertEqual(ev["task_type"], "multiclass_classification")
        self.assertEqual(ev["prediction_kind"], "label")
        self.assertEqual(data_evidence(self.dm, ["0", "1"], ["0.2", "0.9"])["prediction_kind"], "probability")
        self.assertEqual(data_evidence(self.dm, [str(x / 3) for x in range(100)])["task_type"], "regression")

    def test_good_model_agrees_with_data(self):
        model = GoodModel()
        r = interpret_task(model, CONTEXT, self.dm, ["normal", "late", "lost"], ["normal"])
        src = {k: v["source"] for k, v in r["fields"].items()}
        self.assertEqual(src["task_type"], "agree")
        self.assertEqual(src["target_column"], "agree")
        self.assertEqual(src["evaluation_metric"], "agree")
        self.assertEqual(r["fields"]["policies"]["value"]["automl"], "PROHIBITED")
        self.assertEqual(needs_review(r), [])
        self.assertEqual(len(model.prompts), 5)
        for messages in model.prompts:   # small prompts, no data rows
            self.assertLess(sum(len(m["content"]) for m in messages), 4000)
            self.assertNotIn("ORD-00001", json.dumps(messages))

    def test_policies_need_a_quote_from_the_text(self):
        r = interpret_task(OverconfidentRulesModel(), CONTEXT, self.dm, ["normal", "late", "lost"], ["normal"])
        pol = r["fields"]["policies"]
        self.assertEqual(pol["value"]["llm_for_predictions"], "PROHIBITED")      # quote found
        self.assertEqual(pol["value"]["automl"], "PROHIBITED")                   # keyword rule: text bans it
        self.assertEqual(pol["value"]["external_data"], "PROHIBITED")            # ALLOWED without proof, text bans it
        self.assertEqual(pol["value"]["pretrained_models"], "UNKNOWN")           # RESTRICTED without proof
        self.assertEqual(pol["value"]["manual_labeling"], "UNKNOWN")             # ALLOWED without proof
        self.assertEqual(pol["source"], "conflict")
        self.assertIn("policies", needs_review(r))
        rules = r["fields"]["rules"]["value"]
        self.assertEqual(rules[0], "No LLM or AutoML for predictions")
        self.assertNotIn("Teams must submit a video of their screen", rules)      # invented rule dropped
        self.assertTrue(any("External data is not allowed" in x for x in rules))  # sentence behind a decision

    def test_manual_labeling_ban_found_by_keyword(self):
        text = "Prediksi wajib dihasilkan oleh model. Mengisi label secara manual, melakukan hardcoding, dilarang."
        r = interpret_task(OverconfidentRulesModel(), text, self.dm, ["normal"], ["normal"])
        self.assertEqual(r["fields"]["policies"]["value"]["manual_labeling"], "PROHIBITED")

    def test_one_bad_policy_value_does_not_drop_the_others(self):
        r = interpret_task(BadValueModel(), RULES_TEXT, self.dm, ["normal"], ["normal"])
        pol = r["fields"]["policies"]["value"]
        self.assertEqual(pol, {"llm_for_predictions": "PROHIBITED", "automl": "PROHIBITED", "external_data": "UNKNOWN",
                               "pretrained_models": "RESTRICTED", "manual_labeling": "PROHIBITED"})
        self.assertNotEqual(r["fields"]["policies"]["source"], "fallback")
        self.assertTrue(r["fields"]["rules"]["value"])          # rules rebuilt from the text

    def test_bans_come_from_the_text_when_the_model_fails(self):
        r = interpret_task(NoJsonRulesModel(), RULES_TEXT, self.dm, ["normal"], ["normal"])
        pol = r["fields"]["policies"]
        self.assertEqual(pol["source"], "fallback")
        for k in ("llm_for_predictions", "automl", "manual_labeling"):
            self.assertEqual(pol["value"][k], "PROHIBITED", k)
        self.assertEqual(pol["value"]["external_data"], "UNKNOWN")
        self.assertEqual(pol["value"]["pretrained_models"], "RESTRICTED")  # "hanya dapat ... jika": conditional
        self.assertGreaterEqual(len(r["fields"]["rules"]["value"]), 2)
        self.assertIn("policies", needs_review(r))

    def test_normalize_policy_value(self):
        cases = {"prohibited": "PROHIBITED", " Not allowed ": "PROHIBITED", "dilarang": "PROHIBITED",
                 "disallowed": "PROHIBITED", "Allowed": "ALLOWED", "boleh": "ALLOWED", "RESTRICTED (TabPFN only)": "RESTRICTED",
                 "terbatas": "RESTRICTED", "n/a": "UNKNOWN", "": "UNKNOWN", None: "UNKNOWN", 3: "UNKNOWN",
                 "allowed or restricted": "UNKNOWN", "UNKNOWN": "UNKNOWN",
                 "tidak diketahui": "UNKNOWN"}
        for raw, want in cases.items():
            self.assertEqual(normalize_policy_value(raw), want, raw)
        self.assertEqual(normalize_policy_value({"value": "dilarang"}), "PROHIBITED")
        self.assertEqual(normalize_policy_value(["restricted", "allowed"]), "UNKNOWN")

    def test_description_in_spec(self):
        out = self.tmp / "out_desc"
        r = understand_task(self.root, [self.ctx_file], out, client=GoodModel(), name="Toy")
        self.assertTrue(r["spec"]["description"].startswith("Build a classification model"))
        self.assertLessEqual(len(r["spec"]["description"]), 600)

    def test_wrong_model_is_overruled_by_data(self):
        r = interpret_task(WrongModel(), CONTEXT, self.dm, ["normal", "late", "lost"], ["normal"])
        f = r["fields"]
        self.assertEqual(f["task_type"]["value"], "multiclass_classification")
        self.assertEqual(f["task_type"]["source"], "conflict")
        self.assertEqual(f["target_column"]["value"], "status")
        self.assertEqual(f["target_column"]["source"], "fallback")
        self.assertEqual(f["evaluation_metric"]["value"], "macro_f1")
        self.assertEqual(f["metric_direction"]["value"], "maximize")
        self.assertEqual(f["policies"]["source"], "fallback")
        self.assertIn("task_type", needs_review(r))

    def test_without_model(self):
        r = interpret_task(None, CONTEXT, self.dm, ["normal", "late", "lost"], ["normal"])
        self.assertEqual(r["fields"]["evaluation_metric"]["value"], "macro_f1")
        self.assertEqual(r["fields"]["target_column"]["source"], "data")


class PipelineTests(Base):
    def test_understand_writes_valid_spec(self):
        out = self.tmp / "out_good"
        r = understand_task(self.root, [self.ctx_file], out, client=GoodModel(), name="Toy")
        for f in ("data_map.json", "join_plan.json", "context.md", "task_interpretation.json",
                  "competition_spec.json", "task_report.md"):
            self.assertTrue((out / f).is_file(), f)
        spec = r["spec"]
        self.assertEqual((spec["task_type"], spec["target_column"], spec["id_column"]),
                         ("classification", "status", "order_id"))
        self.assertEqual(spec["metadata"]["classes"], ["late", "lost", "normal"])
        self.assertEqual(spec["metadata"]["multi_table"]["main_table"], "orders")
        self.assertTrue(spec["dataset"]["train_path"].endswith("orders.csv"))
        self.assertEqual(CompetitionSpec.from_dict(spec).validate(), [])
        report = (out / "task_report.md").read_text(encoding="utf-8")
        self.assertIn("`macro_f1` | agree", report)
        # second run uses the cached data map
        r2 = understand_task(self.root, [self.ctx_file], out, client=None, name="Toy")
        self.assertTrue(r2["data_map_cached"])

    def test_cli_map_understand_build_show(self):
        out = self.tmp / "out_cli"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(task_main(["map", "--data", str(self.root), "--out", str(out)]), 0)
            self.assertEqual(task_main(["understand", "--data", str(self.root), "--context", str(self.ctx_file),
                                        "--out", str(out), "--no-llm"]), 0)
            self.assertEqual(task_main(["build", "--data", str(self.root), "--out", str(out), "--format", "csv"]), 0)
            self.assertEqual(task_main(["show", "--out", str(out)]), 0)
            self.assertEqual(task_main(["understand", "--data", str(self.root), "--context", str(self.ctx_file),
                                        "--out", str(out)], client=GoodModel()), 0)
        text = buf.getvalue()
        self.assertIn("gabung couriers lewat courier_id", text)
        self.assertIn("Pemahaman task", text)
        build = json.loads((out / "build_report.json").read_text(encoding="utf-8"))
        self.assertEqual(build["reports"]["train"]["main_rows"], 60)
        self.assertEqual(build["reports"]["test"]["main_rows"], 20)

    def test_cli_check_llm(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(task_main(["check-llm"], client=mock.Mock(chat_messages=lambda m: '{"answer": "yes"}')), 0)


class AgentAndOrchestratorTests(Base):
    def test_tools_registered_read_only(self):
        reg = create_default_tool_registry(allowed_roots=[self.tmp], include_task=True)
        self.assertEqual(reg.names[3:], TASK_TOOL_NAMES)
        for item in reg.describe()[3:]:
            self.assertTrue(item["read_only"])
        self.assertIn("include_task", inspect.signature(create_default_tool_registry).parameters)

    def test_tools_answer(self):
        reg = register_task_tools(ToolRegistry(allowed_roots=[self.tmp]))
        before = sorted(p for p in self.tmp.rglob("*"))
        m = reg.execute("task_data_map", {"data_dir": str(self.root)})
        self.assertEqual(m["main_table"], "orders")
        self.assertEqual(m["tables"]["scan_events"]["role"], "child")
        self.assertEqual(sorted(p for p in self.tmp.rglob("*")), before)
        out = self.tmp / "out_tool"
        understand_task(self.root, [self.ctx_file], out, client=None)
        s = reg.execute("task_spec_show", {"out_dir": str(out)})
        self.assertEqual(s["evaluation_metric"], "macro_f1")
        with tempfile.TemporaryDirectory() as outside:
            with self.assertRaises(PermissionError):
                reg.execute("task_data_map", {"data_dir": outside})

    def test_task_command(self):
        assistant = CompetitionAssistant.__new__(CompetitionAssistant)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            self.assertIsNone(assistant.run_task(""))
            code = assistant.run_task(f'map --data "{self.root}"')
            bad = assistant.run_task("nope")
        self.assertEqual(code, 0)
        self.assertEqual(bad, 2)
        self.assertIn("Gunakan: /task", buf.getvalue())
        source = inspect.getsource(CompetitionAssistant)
        with mock.patch.object(CompetitionAssistant, "run_task") as handler:
            CompetitionAssistant.__new__(CompetitionAssistant)._run_command("/task a b")
        handler.assert_called_once_with("a b")
        self.assertIn("include_task=True", source)
        self.assertIn("/task map|context|understand|build|show|train|predict|notebook|check-llm", HELP_TEXT)


if __name__ == "__main__":
    unittest.main()
