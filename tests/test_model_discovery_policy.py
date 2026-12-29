import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from src.model_discovery import (
    ModelCardError,
    PolicyError,
    apply_decision,
    build_policy_report,
    evaluate_dataset,
    evaluate_model,
    find_rule_hints,
    load_model_policy,
    normalize_hub_model,
    policy_from_dict,
    policy_template,
)
from src.model_discovery.__main__ import run as cli_run
from src.model_discovery.competition_policy import DISCLAIMER

SHA = "9" * 40


def hub(repo_id="acme/vit-small", license_value="apache-2.0", params=20_000_000, **extra):
    data = {"id": repo_id, "sha": SHA, "pipeline_tag": "image-classification", "gated": False,
            "cardData": {"license": license_value, "datasets": ["imagenet-1k"]},
            "safetensors": {"parameters": {"F32": params}}}
    for key, value in extra.items():
        if key == "card":
            data["cardData"].update(value)
        else:
            data[key] = value
    return normalize_hub_model(data)


def permissive_policy(**changes):
    data = policy_template()
    data.update({
        "competition": "Demo", "rules_source": "rules page section 4", "verified_by_user": True,
        "pretrained_models": {"status": "ALLOWED", "conditions": [], "rule_text": "Pretrained models are allowed."},
        "external_data": {"status": "ALLOWED", "applies_to_pretrained_weights": True, "conditions": [],
                          "rule_text": "Public data is allowed.", "allowed_datasets": [],
                          "prohibited_datasets": []},
        "licenses": {"default": "UNKNOWN", "by_category": {"permissive": "ALLOWED", "non_commercial": "PROHIBITED"},
                     "by_id": {}, "rule_text": "Models must allow commercial use."},
    })
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            data[key] = {**data[key], **value}
        else:
            data[key] = value
    return policy_from_dict(data)


def statuses(decision):
    return {c.check: c.status for c in decision.checks}


class LoadPolicyTests(unittest.TestCase):
    def test_template_is_all_unknown(self):
        template = policy_template({"name": "Claim audit"})
        self.assertEqual(template["competition"], "Claim audit")
        self.assertFalse(template["verified_by_user"])
        policy = policy_from_dict(template)
        decision = evaluate_model(hub(), policy)
        self.assertEqual(decision.status, "UNKNOWN")
        self.assertFalse(decision.is_permitted)

    def test_validation_errors(self):
        bad_cases = [
            {"schema": "other"},
            {**policy_template(), "extra_field": 1},
            {**policy_template(), "pretrained_models": {"status": "MAYBE"}},
            {**policy_template(), "pretrained_models": {"stauts": "ALLOWED"}},
            {**policy_template(), "verified_by_user": "yes"},
            {**policy_template(), "licenses": {"by_category": {"free": "ALLOWED"}}},
            {**policy_template(), "limits": {"max_parameters": -1}},
            {**policy_template(), "limits": {"max_parameters": 1.5}},
            {**policy_template(), "models": {"restricted": [{"pattern": ""}]}},
            {**policy_template(), "external_data": {"applies_to_pretrained_weights": "no"}},
            ["not", "a", "dict"],
        ]
        for data in bad_cases:
            with self.subTest(data=str(data)[:80]), self.assertRaises(PolicyError):
                policy_from_dict(data)

    def test_case_insensitive_status_and_hash(self):
        data = policy_template()
        data["pretrained_models"]["status"] = "allowed"
        policy = policy_from_dict(data)
        self.assertEqual(policy.data["pretrained_models"]["status"], "ALLOWED")
        self.assertEqual(len(policy.sha256), 64)
        self.assertNotEqual(policy.sha256, policy_from_dict(policy_template()).sha256)

    def test_load_file_standalone_and_embedded(self):
        with tempfile.TemporaryDirectory() as tmp:
            standalone = Path(tmp) / "policy.json"
            standalone.write_text(json.dumps(policy_template()), encoding="utf-8")
            self.assertEqual(load_model_policy(standalone).path, str(standalone))
            embedded = Path(tmp) / "competition.json"
            embedded.write_text(json.dumps({"name": "X", "metadata": {"model_policy": policy_template()}}),
                                encoding="utf-8")
            self.assertFalse(load_model_policy(embedded).verified)
            plain = Path(tmp) / "spec.json"
            plain.write_text(json.dumps({"name": "X", "constraints": []}), encoding="utf-8")
            with self.assertRaises(PolicyError):
                load_model_policy(plain)
            broken = Path(tmp) / "broken.json"
            broken.write_text("{", encoding="utf-8")
            with self.assertRaises(PolicyError):
                load_model_policy(broken)
            with self.assertRaises(PolicyError):
                load_model_policy(Path(tmp) / "missing.json")

    def test_rule_hints_are_not_parsed(self):
        spec = {"name": "X", "description": "Predict claims.",
                "constraints": ["Pretrained models from Hugging Face are allowed.", "Rank claims."]}
        hints = find_rule_hints(spec)
        self.assertEqual([h["field"] for h in hints], ["constraints[0]"])
        self.assertIn("pretrain", hints[0]["matched_words"])
        self.assertEqual(policy_template(spec)["pretrained_models"]["status"], "UNKNOWN")
        self.assertEqual(find_rule_hints(None), [])


class EvaluateTests(unittest.TestCase):
    def test_no_policy_is_unknown(self):
        decision = evaluate_model(hub(), None)
        self.assertEqual(decision.status, "UNKNOWN")
        self.assertIn("no policy file", decision.summary)

    def test_all_allowed_with_verified_policy(self):
        decision = evaluate_model(hub(), permissive_policy())
        self.assertEqual(decision.status, "ALLOWED", decision.summary)
        self.assertTrue(decision.is_permitted)
        self.assertEqual(statuses(decision)["model_list"], "NOT_APPLICABLE")
        license_check = next(c for c in decision.checks if c.check == "license")
        self.assertEqual(license_check.rule, "licenses.by_category.permissive")
        self.assertEqual(license_check.rule_text, "Models must allow commercial use.")
        self.assertEqual(decision.policy["verified_by_user"], True)

    def test_unverified_policy_never_allows(self):
        decision = evaluate_model(hub(), permissive_policy(verified_by_user=False))
        self.assertEqual(decision.status, "UNKNOWN")
        self.assertIn("not marked verified_by_user", decision.summary)

    def test_prohibited_pretrained_wins_over_allow_list(self):
        policy = permissive_policy(pretrained_models={"status": "PROHIBITED"},
                                   models={"allowed": ["acme/*"]})
        decision = evaluate_model(hub(), policy)
        self.assertEqual(decision.status, "PROHIBITED")
        self.assertIn("pretrained_models", decision.summary)
        self.assertEqual(statuses(decision)["model_list"], "ALLOWED")

    def test_unknown_area_blocks_permission(self):
        policy = permissive_policy(external_data={"applies_to_pretrained_weights": None})
        decision = evaluate_model(hub(), policy)
        self.assertEqual(decision.status, "UNKNOWN")
        self.assertIn("external_data", decision.summary)

    def test_restricted_collects_conditions(self):
        policy = permissive_policy(pretrained_models={"status": "RESTRICTED",
                                                      "conditions": ["model must be public before the deadline"]})
        decision = evaluate_model(hub(), policy)
        self.assertEqual(decision.status, "RESTRICTED")
        self.assertEqual(decision.conditions, ["pretrained_models: model must be public before the deadline"])
        no_conditions = evaluate_model(hub(), permissive_policy(pretrained_models={"status": "RESTRICTED"}))
        self.assertIn("lists no conditions", no_conditions.conditions[0])

    def test_model_lists(self):
        policy = permissive_policy(models={"prohibited": ["bad-org/*"], "restricted": [
            {"pattern": "meta/*", "conditions": ["accept license"]}], "allowed": ["acme/vit-small"]})
        self.assertEqual(evaluate_model(hub("Bad-Org/model"), policy).status, "PROHIBITED")
        restricted = evaluate_model(hub("meta/model"), policy)
        self.assertEqual(statuses(restricted)["model_list"], "RESTRICTED")
        only = permissive_policy(models={"only_listed": True, "allowed": ["acme/vit-small"]})
        self.assertEqual(evaluate_model(hub("acme/vit-small"), only).status, "ALLOWED")
        unlisted = evaluate_model(hub("other/model"), only)
        self.assertEqual(unlisted.status, "PROHIBITED")
        self.assertIn("only listed models", unlisted.summary)

    def test_license_rules(self):
        policy = permissive_policy()
        self.assertEqual(evaluate_model(hub(license_value="cc-by-nc-4.0"), policy).status, "PROHIBITED")
        gpl = evaluate_model(hub(license_value="gpl-3.0"), policy)
        self.assertEqual(statuses(gpl)["license"], "UNKNOWN")
        self.assertIn("policy default is UNKNOWN", next(c.reason for c in gpl.checks if c.check == "license"))
        by_id = permissive_policy(licenses={"by_id": {"GPL-3.0": "ALLOWED"}})
        self.assertEqual(evaluate_model(hub(license_value="gpl-3.0"), by_id).status, "ALLOWED")
        both = evaluate_model(hub(license_value=["mit", "cc-by-nc-4.0"]), policy)
        self.assertEqual(both.status, "PROHIBITED")

    def test_external_data_rules(self):
        not_applicable = permissive_policy(external_data={"applies_to_pretrained_weights": False,
                                                          "status": "PROHIBITED"})
        self.assertEqual(statuses(evaluate_model(hub(), not_applicable))["external_data"], "NOT_APPLICABLE")
        prohibited = permissive_policy(external_data={"prohibited_datasets": ["imagenet-*"]})
        self.assertEqual(evaluate_model(hub(), prohibited).status, "PROHIBITED")
        listed = permissive_policy(external_data={"status": "UNKNOWN", "allowed_datasets": ["imagenet-1k"]})
        self.assertEqual(statuses(evaluate_model(hub(), listed))["external_data"], "ALLOWED")
        no_datasets = normalize_hub_model({"id": "a/b", "sha": SHA, "gated": False,
                                           "cardData": {"license": "mit"},
                                           "safetensors": {"parameters": {"F32": 10}}})
        decision = evaluate_model(no_datasets, permissive_policy())
        self.assertEqual(statuses(decision)["external_data"], "UNKNOWN")

    def test_limits(self):
        policy = permissive_policy(limits={"max_parameters": 10_000_000, "max_memory_gb": 1.0})
        decision = evaluate_model(hub(params=50_000_000), policy)
        self.assertEqual(decision.status, "PROHIBITED")
        self.assertEqual(statuses(decision)["max_parameters"], "PROHIBITED")
        self.assertEqual(statuses(decision)["max_memory_gb"], "ALLOWED")
        unknown_size = normalize_hub_model({"id": "a/b", "sha": SHA, "gated": False,
                                            "cardData": {"license": "mit", "datasets": ["x"]}})
        self.assertEqual(statuses(evaluate_model(unknown_size, policy))["max_parameters"], "UNKNOWN")
        gated = evaluate_model(hub(gated="manual"), permissive_policy())
        self.assertEqual(statuses(gated)["gated_model"], "UNKNOWN")
        gated_ok = evaluate_model(hub(gated="manual"), permissive_policy(limits={"gated_models": "ALLOWED"}))
        self.assertEqual(gated_ok.status, "ALLOWED")
        pinned = permissive_policy(limits={"require_pinned_revision": True})
        unpinned = normalize_hub_model({"id": "a/b", "gated": False, "cardData": {"license": "mit", "datasets": ["x"]}})
        self.assertEqual(statuses(evaluate_model(unpinned, pinned))["pinned_revision"], "UNKNOWN")

    def test_every_check_is_traceable(self):
        decision = evaluate_model(hub(), permissive_policy(limits={"max_parameters": 10 ** 9}))
        for check in decision.to_dict()["checks"]:
            self.assertTrue(check["reason"])
            if check["status"] != "NOT_APPLICABLE":
                self.assertTrue(check["rule"])

    def test_apply_decision_and_report(self):
        record = hub()
        unknown = evaluate_model(record, None)
        updated = apply_decision(record, unknown)
        self.assertEqual(updated.competition_status, "UNKNOWN")
        self.assertIn("Not permission", updated.competition_note)
        allowed = apply_decision(record, evaluate_model(record, permissive_policy()))
        self.assertTrue(allowed.is_usable_for_competition)
        self.assertEqual(record.competition_status, "UNKNOWN")  # original unchanged
        report = build_policy_report([unknown], None)
        self.assertEqual(report["summary"]["UNKNOWN"], 1)
        self.assertEqual(report["phase"], "10.4")
        self.assertIn("UNKNOWN is never permission", DISCLAIMER)

    def test_dataset_rules_and_input_errors(self):
        policy = permissive_policy(external_data={"status": "RESTRICTED", "conditions": ["public"],
                                                  "prohibited_datasets": ["private/*"],
                                                  "allowed_datasets": ["glue"]})
        self.assertEqual(evaluate_dataset("private/x", policy).status, "PROHIBITED")
        self.assertEqual(evaluate_dataset("glue", policy).status, "ALLOWED")
        self.assertEqual(evaluate_dataset("other", policy).conditions, ("public",))
        self.assertEqual(evaluate_dataset("glue", permissive_policy(verified_by_user=False)).status, "UNKNOWN")
        self.assertEqual(evaluate_dataset("glue", None).status, "UNKNOWN")
        with self.assertRaises(ModelCardError):
            evaluate_model({"id": "x"}, None)
        with self.assertRaises(PolicyError):
            evaluate_model(hub(), {"schema": "aica-model-policy/1"})


class PolicyCliTests(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli_run(argv)
        return code, out.getvalue(), err.getvalue()

    def test_template_and_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec = Path(tmp) / "competition.json"
            spec.write_text(json.dumps({"name": "Demo", "constraints": ["External data is not allowed."]}),
                            encoding="utf-8")
            policy_path = Path(tmp) / "policy.json"
            code, out, _ = self.run_cli(["policy", "template", "--competition-spec", str(spec),
                                         "--output", str(policy_path)])
            self.assertEqual(code, 0)
            self.assertIn("not parsed", out)
            self.assertEqual(json.loads(policy_path.read_text(encoding="utf-8"))["competition"], "Demo")
            code, _, err = self.run_cli(["policy", "template", "--output", str(policy_path)])
            self.assertEqual(code, 2)
            self.assertIn("not overwritten", err)

            report = Path(tmp) / "discover.json"
            report.write_text(json.dumps({"ranked": [{"record": hub().to_dict()}]}), encoding="utf-8")
            code, out, _ = self.run_cli(["policy", "check", "--policy", str(policy_path), "--report", str(report),
                                         "--cache-dir", str(Path(tmp) / "c")])
            self.assertEqual(code, 0)
            data = json.loads(out)
            self.assertEqual(data["decisions"][0]["status"], "UNKNOWN")
            self.assertEqual(data["policy"]["competition"], "Demo")

            filled = copy.deepcopy(json.loads(policy_path.read_text(encoding="utf-8")))
            filled["pretrained_models"]["status"] = "PROHIBITED"
            policy_path.write_text(json.dumps(filled), encoding="utf-8")
            code, out, _ = self.run_cli(["policy", "check", "--policy", str(policy_path), "--report", str(report),
                                         "--cache-dir", str(Path(tmp) / "c")])
            self.assertEqual(json.loads(out)["decisions"][0]["status"], "PROHIBITED")

    def test_check_without_policy_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "r.json"
            report.write_text(json.dumps({"records": [hub().to_dict()]}), encoding="utf-8")
            code, out, _ = self.run_cli(["policy", "check", "--report", str(report),
                                         "--cache-dir", str(Path(tmp) / "c")])
            self.assertEqual(code, 0)
            data = json.loads(out)
            self.assertIn("no --policy given: every model is UNKNOWN", data["warnings"])
            code, _, err = self.run_cli(["policy", "check", "--cache-dir", str(Path(tmp) / "c")])
            self.assertEqual(code, 2)
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps({"schema": "aica-model-policy/1", "typo": 1}), encoding="utf-8")
            code, _, err = self.run_cli(["policy", "check", "--policy", str(bad), "--report", str(report)])
            self.assertEqual(code, 2)
            self.assertIn("unknown field", err)


if __name__ == "__main__":
    unittest.main()
