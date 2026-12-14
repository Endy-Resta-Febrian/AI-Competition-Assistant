"""Phase 19.3: OCR text without spaces - matching, re-spacing, rule filtering and policies."""

import json
import unittest

from src.task_intelligence import context as ctx
from src.task_intelligence.interpret import (POLICY_KEYS, _add_trigger_rules, _keyword_policy, _text_rules, interpret_task,
                                             needs_review, quote_in_text, step_rules)
from src.task_intelligence.schema import build_data_map
from src.task_intelligence.textclean import approx_contains, norm, respace, rule_is_clean
from tests.test_task_intelligence_schema import make_competition

# text as the OCR of the dark screenshots returned it on the project machine (spaces lost, symbols damaged)
GARBLED = """Batas penggunaan metode dan model
Prediksiwajibdihasilkanolehmodel.Mengisilabelsecaramanual,melakukanhardcoding,ataumengirimprediksiyangtidakdihasilkan
model dilarang
LLM,AutoML,danAlgeneratiftidakbolehdigunakanuntukmenghasilkanprediksiataukontenkeluaranyangmenjadibagiandari
submission.
Tabular Foundation Model,misalnya TabPFN,hanya dapat digunakan jika bobotnya tersedia untuk publik dan dijalankan sendiri oleh tim.
Notebookdanberkasmodel
Setiap timwajibmenyerahkannotebookyang menjelaskanpemrosesandata,penggabungan tabel,pembuatanfitur,pengembanganmodel,pelatihan,dancaramenghasilkanprediksi.
Notebookharusdapatdijalankanuntukmelakukan inferensi tanpamelatih ulangmodel dari awal.
Simpan dan sertakanberkasmodel bersamaotebook.Formatyang dapat diterima antara lain.pkl,-jobLib,\u00b7json,.txt
model tanpapelatihanulang.
Notebook harusmenyimpankodeyangmenghasilkankeluaranyangditampilkan.Hasilprediksiyang dimasukkansecara manual tidak dianggapsebagaikeluaranmodel.
"""

JUNK = ["model tanpapelatihanulang.",
        "Simpan dan sertakanberkasmodel bersamaotebook.Formatyang dapat diterima antara lain.pkl,-jobLib,\u00b7json,.txt",
        "x" * 10, "a b c d e f"]


class FakeModel:
    """Answers the rules question with a paraphrased quote and one unusable value."""

    def __init__(self, reply):
        self.reply = reply

    def chat_messages(self, messages):
        return self.reply


class TextCleanTests(unittest.TestCase):
    def test_norm_and_approx(self):
        self.assertEqual(norm("Tidak Boleh, \u00c0\u00c9!"), "tidakbolehae")
        self.assertTrue(approx_contains(norm("kami melarang dilarang"), norm("dilarang")))
        self.assertTrue(approx_contains(norm("LLM,AutoML,danAlgeneratiftidakboleh"), norm("tidak boleh")))
        self.assertTrue(approx_contains(norm("tidak bolhe"), norm("tidak boleh")))           # one OCR typo
        self.assertFalse(approx_contains(norm("hanya dapat digunakan jika bobotnya tersedia"), norm("dilarang")))
        self.assertFalse(approx_contains("abc", norm("")))

    def test_respace(self):
        self.assertEqual(respace("Notebookharusdapatdijalankanuntukmelakukan inferensi tanpamelatih ulangmodel dari awal."),
                         "Notebook harus dapat dijalankan untuk melakukan inferensi tanpa melatih ulang model dari awal.")
        self.assertEqual(respace("shipment_id status_penanganan customers"), "shipment_id status_penanganan customers")
        self.assertEqual(respace("pemrosesan"), "pemrosesan")                                # a known word stays whole
        self.assertEqual(respace("Notebookfoobarbazqux"), "Notebookfoobarbazqux")            # mostly unknown: untouched

    def test_rule_is_clean(self):
        for bad in JUNK:
            self.assertFalse(rule_is_clean(respace(bad)), bad)
        self.assertTrue(rule_is_clean(respace("Setiap timwajibmenyerahkannotebookyang menjelaskanpemrosesandata.")))
        self.assertTrue(rule_is_clean("LLM and AutoML must not be used to produce the predictions."))

    def test_quality_warning(self):
        self.assertTrue(ctx.ocr_quality_warnings("a" * 300))
        self.assertEqual(ctx.ocr_quality_warnings("word " * 100), [])


class PolicyOnGarbledTextTests(unittest.TestCase):
    def test_bans_found_without_spaces(self):
        found = {k: _keyword_policy(GARBLED, k) for k in POLICY_KEYS}
        self.assertEqual(found, {"llm_for_predictions": "PROHIBITED", "automl": "PROHIBITED", "external_data": None,
                                 "pretrained_models": "RESTRICTED",
                                 "manual_labeling": "PROHIBITED"})

    def test_text_rules_are_clean(self):
        rules = _text_rules(GARBLED)
        self.assertEqual(len(rules), 2)
        self.assertTrue(rules[0].startswith("Mengisi label secara manual"))
        self.assertTrue(all(rule_is_clean(r, min_words=5) for r in rules))

    def test_quote_check_ignores_spaces_case_and_punctuation(self):
        text_norm = norm(GARBLED)
        self.assertTrue(quote_in_text("LLM, AutoML, dan AI generatif tidak boleh digunakan", text_norm))
        self.assertTrue(quote_in_text("Mengisi label secara manual, melakukan hardcoding", text_norm))
        self.assertTrue(quote_in_text("Mengisi label secara manuall melakukan hardcoding", text_norm))     # typo
        self.assertFalse(quote_in_text("Peserta boleh memakai data eksternal apa saja", text_norm))
        self.assertFalse(quote_in_text("short", text_norm))

    def test_model_with_paraphrased_quotes_keeps_its_answers(self):
        reply = json.dumps({
            "policies": {"llm_for_predictions": "prohibited", "automl": "PROHIBITED", "external_data": "unknown",
                         "pretrained_models": "RESTRICTED", "manual_labeling": "Not allowed"},
            "proof": {"llm_for_predictions": "LLM, AutoML, dan AI generatif tidak boleh digunakan",
                      "automl": "LLM, AutoML, dan AI generatif tidak boleh digunakan",
                      "pretrained_models": "Tabular Foundation Model, misalnya TabPFN, hanya dapat digunakan jika bobotnya tersedia untuk publik",
                      "manual_labeling": "Mengisi label secara manual, melakukan hardcoding"},
            "rules": ["Setiap tim wajib menyerahkan notebook yang menjelaskan pemrosesan data", "model tanpapelatihanulang.",
                      "Simpan dan sertakanberkasmodel bersamaotebook.Formatyang dapat diterima antara lain.pkl,-jobLib,\u00b7json,.txt"]})
        pol, rules = step_rules(FakeModel(reply), ctx.split_sections(GARBLED))
        self.assertEqual(pol.value, {"llm_for_predictions": "PROHIBITED", "automl": "PROHIBITED",
                                     "external_data": "UNKNOWN", "pretrained_models": "RESTRICTED",
                                     "manual_labeling": "PROHIBITED"})
        self.assertEqual(pol.source, "model")
        self.assertEqual(rules.value[0], "Setiap tim wajib menyerahkan notebook yang menjelaskan pemrosesan data")
        joined = " ".join(rules.value)           # the sentences behind each decision are listed too
        self.assertIn("Mengisi label secara manual", joined)
        self.assertIn("Tabular Foundation Model", joined)
        self.assertNotIn("jobLib", joined)

    def test_model_failure_still_gives_bans_and_clean_rules(self):
        pol, rules = step_rules(FakeModel("I cannot answer that."), ctx.split_sections(GARBLED))
        self.assertEqual(pol.source, "fallback")
        for k in ("llm_for_predictions", "automl", "manual_labeling"):
            self.assertEqual(pol.value[k], "PROHIBITED", k)
        self.assertEqual(pol.value["pretrained_models"], "RESTRICTED")
        self.assertEqual(len(rules.value), 3)
        for r in rules.value:
            self.assertTrue(rule_is_clean(r, min_words=5), r)

    def test_unusable_value_and_wrong_quotes_on_garbled_text(self):
        reply = json.dumps({
            "policies": {"llm_for_predictions": "PROHIBITED", "automl": "PROHIBITED", "external_data": ["x"],
                         "pretrained_models": "maybe", "manual_labeling": "ALLOWED"},
            "proof": {"automl": "this quote is not in the text at all, sorry"}, "rules": "none"})
        pol, rules = step_rules(FakeModel(reply), ctx.split_sections(GARBLED))
        self.assertEqual(pol.value["automl"], "PROHIBITED")          # keyword rule, not the model
        self.assertEqual(pol.value["manual_labeling"], "PROHIBITED")
        self.assertEqual(pol.value["external_data"], "UNKNOWN")
        self.assertEqual(pol.value["pretrained_models"], "RESTRICTED")     # "maybe" is unusable, the text decides
        self.assertEqual(pol.source, "conflict")
        self.assertEqual(len(rules.value), 3)


# the ban word ended up on its own line, capitalised: a sentence split would separate it from "manual"
SPLIT_BAN = """Prediksi wajib dihasilkan oleh model.
Mengisi label secara manual, melakukan hardcoding,atau mengirim prediksi yang tidak dihasilkan
Model dilarang
LLM, AutoML,dan Al generatif tidak boleh digunakan untuk menghasilkan prediksi.
Tabular Foundation Model,misalnya TabPFN,hanya dapat digunakan jika bobotnya tersedia untuk publik dan dijalankan sendiri oleh tim.
"""


class WindowAndConditionTests(unittest.TestCase):
    def test_manual_ban_survives_a_bad_line_break(self):
        self.assertEqual(_keyword_policy(SPLIT_BAN, "manual_labeling"), "PROHIBITED")
        rules = _text_rules(SPLIT_BAN)
        pol = {k: _keyword_policy(SPLIT_BAN, k) or "UNKNOWN" for k in POLICY_KEYS}
        self.assertEqual(pol["manual_labeling"], "PROHIBITED")
        self.assertTrue(any("manual" in r.lower() for r in _add_trigger_rules(rules, SPLIT_BAN, pol)))

    def test_no_ban_word_no_prohibition(self):
        text = "Peserta boleh mengisi label secara manual untuk analisis awal. Hasil akhir tetap dari model."
        self.assertIsNone(_keyword_policy(text, "manual_labeling"))

    def test_conditional_sentence_is_restricted(self):
        self.assertEqual(_keyword_policy(SPLIT_BAN, "pretrained_models"), "RESTRICTED")
        self.assertEqual(_keyword_policy("Pretrained models may be used only if the weights are public.", "pretrained_models"),
                         "RESTRICTED")
        self.assertEqual(_keyword_policy("External data is not allowed.", "external_data"), "PROHIBITED")

    def test_model_that_puts_the_quote_in_the_value(self):
        """Seen on the project machine: the model copied sentence text into the value fields."""
        reply = json.dumps({
            "policies": {"llm_for_predictions": "LLM, AutoML, dan AI generatif tidak boleh digunakan",
                         "automl": "LLM, AutoML, dan AI generatif tidak boleh digunakan",
                         "external_data": "UNKNOWN", "pretrained_models": "Tabular Foundation Model, misalnya TabPFN",
                         "manual_labeling": "UNKNOWN"},
            "proof": {}, "rules": ["Prediksi wajib dihasilkan oleh model."]})
        pol, rules = step_rules(FakeModel(reply), ctx.split_sections(SPLIT_BAN))
        self.assertEqual(pol.value, {"llm_for_predictions": "PROHIBITED", "automl": "PROHIBITED",
                                     "external_data": "UNKNOWN", "pretrained_models": "RESTRICTED",
                                     "manual_labeling": "PROHIBITED"})
        self.assertEqual(pol.source, "model")                 # nothing contradicted the text: no review needed
        self.assertEqual(pol.errors, [])
        joined = " ".join(rules.value)
        self.assertIn("Mengisi label secara manual", joined)
        self.assertIn("Tabular Foundation Model", joined)

    def test_allowed_is_corrected_when_the_text_is_conditional(self):
        reply = json.dumps({"policies": {"llm_for_predictions": "UNKNOWN", "automl": "UNKNOWN", "external_data": "UNKNOWN",
                                         "pretrained_models": "ALLOWED", "manual_labeling": "UNKNOWN"},
                            "proof": {"pretrained_models": "Tabular Foundation Model, misalnya TabPFN, hanya dapat digunakan"},
                            "rules": []})
        pol, _ = step_rules(FakeModel(reply), ctx.split_sections(SPLIT_BAN))
        self.assertEqual(pol.value["pretrained_models"], "RESTRICTED")
        self.assertEqual(pol.source, "conflict")


class EndToEndGarbledTests(unittest.TestCase):
    def test_interpret_task_with_garbled_context(self):
        import shutil
        import tempfile
        from pathlib import Path
        tmp = tempfile.mkdtemp(prefix="aica_p193_")
        try:
            dm = build_data_map(make_competition(Path(tmp) / "c"), sample_rows=1000)
            r = interpret_task(FakeModel("not json"), GARBLED, dm, ["normal", "late", "lost"], ["normal"])
            pol = r["fields"]["policies"]["value"]
            self.assertEqual((pol["llm_for_predictions"], pol["automl"], pol["manual_labeling"]),
                             ("PROHIBITED", "PROHIBITED", "PROHIBITED"))
            self.assertIn("policies", needs_review(r))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
