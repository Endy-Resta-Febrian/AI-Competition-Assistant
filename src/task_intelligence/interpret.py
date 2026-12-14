"""Task interpretation with a small local model (Phase 19.3).

Designed for a 7B model (Qwen2.5-Coder-7B in LM Studio):

* one short question per call, never the whole task at once;
* the prompt holds only the relevant context sections plus facts found by
  code, and the allowed answers are listed (the model picks, it does not
  invent column names);
* the answer must be one small JSON object; it is parsed and validated
  against the data, and on failure the model gets one retry with the error;
* if the model still fails, or contradicts strong data evidence, the
  data-backed answer is used and the field is marked for review.

The model never sees raw rows and never produces predictions: it only reads
the competition text. Every field in the result records where it came from
(``agree``, ``data``, ``model``, ``conflict`` or ``fallback``).
"""

import json
import re
from dataclasses import asdict, dataclass, field

from src.task_intelligence.context import METRICS, detect_metrics, extract_facts, split_sections, squash
from src.task_intelligence.textclean import approx_contains, norm, rule_is_clean, respace


TASK_TYPES = ["binary_classification", "multiclass_classification", "multilabel_classification",
              "regression", "ranking", "other"]
METRIC_NAMES = [m[0] for m in METRICS] + ["other"]
PREDICTION_KINDS = ["label", "probability", "value", "rank"]
POLICY_VALUES = ["ALLOWED", "PROHIBITED", "RESTRICTED", "UNKNOWN"]
POLICY_KEYS = ["llm_for_predictions", "automl", "external_data", "pretrained_models", "manual_labeling"]
MAX_PROMPT_CONTEXT = 2400

SYSTEM = ("You read machine-learning competition descriptions. Answer with ONE JSON object only, "
          "no markdown, no explanation outside the JSON. Use only the allowed values given. "
          "If the text does not say, use the value for unknown.")


@dataclass
class FieldResult:
    name: str
    value: object
    source: str              # agree | data | model | conflict | fallback
    evidence: str = ""
    attempts: int = 0
    errors: list = field(default_factory=list)


class StepError(ValueError):
    pass


# ---------------------------------------------------------------- helpers

def parse_json_object(text):
    """First JSON object in a model reply (tolerates ```json fences and text around it)."""
    if not isinstance(text, str):
        raise StepError("reply is not text")
    t = re.sub(r"```(?:json)?", "", text)
    start = t.find("{")
    if start < 0:
        raise StepError("no JSON object in reply")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(t[start:i + 1])
                except json.JSONDecodeError as e:
                    raise StepError(f"invalid JSON: {e.msg}") from e
                if not isinstance(obj, dict):
                    raise StepError("JSON must be an object")
                return obj
    raise StepError("unterminated JSON object")


def relevant_context(sections, keywords, limit=MAX_PROMPT_CONTEXT):
    """Sections ranked by keyword hits (space-free match, OCR-safe), cut to ``limit`` chars."""
    kws = [re.sub(r"\s+", "", k.lower()) for k in keywords if k]
    scored = []
    for i, (title, body) in enumerate(sections):
        sq = re.sub(r"\s+", "", (title + body).lower())
        score = sum(sq.count(k) for k in kws)
        scored.append((-score, i, title, body))
    scored.sort()
    out, size = [], 0
    for score, _i, title, body in scored:
        if score == 0 and out:
            break
        chunk = f"[{title}]\n{body.strip()}"
        if size + len(chunk) > limit:
            chunk = chunk[: max(0, limit - size)]
        if chunk:
            out.append(chunk)
            size += len(chunk)
        if size >= limit:
            break
    return "\n\n".join(out)


def ask(client, prompt, validate, retries=1):
    """Ask one question; returns (value, attempts, errors). Raises StepError after the retries."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    errors = []
    for attempt in range(retries + 1):
        reply = client.chat_messages(messages)
        try:
            obj = parse_json_object(reply)
            return validate(obj), attempt + 1, errors
        except StepError as e:
            errors.append(str(e))
            messages = messages + [
                {"role": "assistant", "content": str(reply)[:1500]},
                {"role": "user", "content": f"That answer is invalid: {e}. Reply again with ONE JSON object "
                                            "that follows the rules exactly."},
            ]
    raise StepError("; ".join(errors))


def _choice(obj, key, allowed):
    v = obj.get(key)
    if not isinstance(v, str):
        raise StepError(f"'{key}' must be a string, one of {allowed}")
    v = v.strip()
    for a in allowed:
        if v.lower() == str(a).lower():
            return a
    raise StepError(f"'{key}'={v!r} is not one of {allowed}")


def _evidence(obj):
    e = obj.get("evidence", "")
    return e.strip()[:200] if isinstance(e, str) else ""


# ---------------------------------------------------------------- data evidence

def data_evidence(dm, target_values=None, sample_submission_values=None):
    """What the data alone says, before any model call."""
    ev = {"id_column": dm.id_column or None, "target_candidates": list(dm.target_columns),
          "classes": None, "task_type": None, "prediction_kind": None}
    if target_values is not None:
        vals = [v for v in target_values if v is not None and str(v) != "nan"]
        uniq = sorted({str(v) for v in vals})
        numeric = all(_is_number(v) for v in uniq)
        if not numeric or len(uniq) <= 20:
            ev["classes"] = uniq
            if len(uniq) == 2:
                ev["task_type"] = "binary_classification"
            elif not numeric or len(uniq) <= 20:
                ev["task_type"] = "multiclass_classification" if len(uniq) > 2 else None
        elif numeric:
            ev["task_type"] = "regression"
    if sample_submission_values is not None:
        vals = [str(v) for v in sample_submission_values if str(v) != "nan"]
        if vals and ev["classes"] and all(v in ev["classes"] for v in vals):
            ev["prediction_kind"] = "label"
        elif vals and all(_is_number(v) for v in vals):
            nums = [float(v) for v in vals]
            if all(0.0 <= x <= 1.0 for x in nums) and any(0 < x < 1 for x in nums):
                ev["prediction_kind"] = "probability"
            else:
                ev["prediction_kind"] = "value" if ev["task_type"] == "regression" else None
    return ev


def _is_number(v):
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def _merge(name, model_value, data_value, evidence="", attempts=0, errors=None, strong=True):
    """Combine a model answer with the data answer. Data wins a conflict when it is strong."""
    errors = errors or []
    if model_value is None and data_value is None:
        return FieldResult(name, None, "fallback", evidence, attempts, errors)
    if model_value is None:
        return FieldResult(name, data_value, "fallback" if errors else "data", evidence, attempts, errors)
    if data_value is None:
        return FieldResult(name, model_value, "model", evidence, attempts, errors)
    if model_value == data_value:
        return FieldResult(name, model_value, "agree", evidence, attempts, errors)
    value = data_value if strong else model_value
    return FieldResult(name, value, "conflict", evidence, attempts,
                       errors + [f"model said {model_value!r}, data says {data_value!r}"])


# ---------------------------------------------------------------- steps

def step_task_type(client, sections, facts, ev):
    ctx = relevant_context(sections, ["goal", "tujuan", "predict", "prediksi", "klasifikasi", "classification",
                                      "regression", "regresi", "kelas", "class", "label"])
    prompt = (f"Competition text:\n{ctx}\n\n"
              f"Facts from the data: target candidates {facts.get('target_candidates') or ev['target_candidates']}, "
              f"number of distinct target values {len(ev['classes']) if ev['classes'] else 'many/unknown'}.\n"
              f"Question: what kind of task is this?\n"
              f'Reply as {{"task_type": one of {TASK_TYPES}, "evidence": "short quote from the text"}}')
    try:
        v, n, errs = ask(client, prompt, lambda o: (_choice(o, "task_type", TASK_TYPES), _evidence(o)))
        return _merge("task_type", v[0], ev["task_type"], v[1], n, errs)
    except StepError as e:
        return _merge("task_type", None, ev["task_type"], "", 2, [str(e)])


def step_columns(client, sections, facts, dm, ev):
    id_choices = [c for c in dict.fromkeys(list(dm.submission_columns[:1]) + [dm.id_column]) if c]
    main = dm.table(dm.main_table)
    tgt_choices = list(dict.fromkeys(ev["target_candidates"] + (dm.submission_columns[1:] if dm.submission_columns else [])))
    if not tgt_choices and main is not None:
        tgt_choices = main.column_names
    ctx = relevant_context(sections, tgt_choices + id_choices + ["target", "submission", "prediksikan", "predict"])
    prompt = (f"Competition text:\n{ctx}\n\n"
              f"Question: which column must be predicted, and which column identifies each row of the submission?\n"
              f"Allowed target columns: {tgt_choices}\nAllowed id columns: {id_choices or ['unknown']}\n"
              f'Reply as {{"target_column": "...", "id_column": "...", "evidence": "short quote"}}')

    def check(o):
        t = _choice(o, "target_column", tgt_choices) if tgt_choices else None
        i = _choice(o, "id_column", id_choices) if id_choices else None
        if t is not None and t == i:
            raise StepError("target_column and id_column must differ")
        return t, i, _evidence(o)

    data_target = ev["target_candidates"][0] if len(ev["target_candidates"]) == 1 else None
    try:
        (t, i, e), n, errs = ask(client, prompt, check)
        return (_merge("target_column", t, data_target, e, n, errs),
                _merge("id_column", i, ev["id_column"], e, n, errs))
    except StepError as err:
        return (_merge("target_column", None, data_target, "", 2, [str(err)]),
                _merge("id_column", None, ev["id_column"], "", 2, [str(err)]))


def step_metric(client, sections, facts):
    found = facts.get("metrics") or []
    data_metric = found[0]["metric"] if len(found) == 1 else None
    ctx = relevant_context(sections, ["metric", "metrik", "evaluation", "evaluasi", "score", "dinilai", "skor"]
                           + [m["metric"] for m in found])
    prompt = (f"Competition text:\n{ctx}\n\n"
              f"Metric names found by keyword search: {[m['metric'] for m in found] or 'none'}.\n"
              f"Question: which metric scores the submission, and is higher or lower better?\n"
              f'Reply as {{"metric": one of {METRIC_NAMES}, "direction": "maximize" or "minimize", '
              f'"evidence": "short quote"}}')

    def check(o):
        m = _choice(o, "metric", METRIC_NAMES)
        d = _choice(o, "direction", ["maximize", "minimize"])
        known = {x[0]: x[2] for x in METRICS}
        if m in known and known[m] != d:
            raise StepError(f"{m} is always {known[m]}d")
        return m, d, _evidence(o)

    known_dir = {x[0]: x[2] for x in METRICS}
    try:
        (m, d, e), n, errs = ask(client, prompt, check)
        mf = _merge("evaluation_metric", m, data_metric, e, n, errs, strong=data_metric is not None)
        return mf, FieldResult("metric_direction", known_dir.get(mf.value, d), mf.source, e, n, [])
    except StepError as err:
        mf = _merge("evaluation_metric", None, data_metric, "", 2, [str(err)])
        return mf, FieldResult("metric_direction", known_dir.get(mf.value), mf.source, "", 2, [])


def step_submission(client, sections, dm, ev):
    ctx = relevant_context(sections, ["submission", "sample_submission", "format", "probab", "label", "kolom"])
    prompt = (f"Competition text:\n{ctx}\n\n"
              f"Facts: sample submission columns {dm.submission_columns or 'unknown'}.\n"
              f"Question: what goes in the prediction column: a class label, a probability, a numeric value or a rank?\n"
              f'Reply as {{"prediction_kind": one of {PREDICTION_KINDS}, "evidence": "short quote"}}')
    try:
        (k, e), n, errs = ask(client, prompt, lambda o: (_choice(o, "prediction_kind", PREDICTION_KINDS), _evidence(o)))
        return _merge("prediction_kind", k, ev["prediction_kind"], e, n, errs)
    except StepError as err:
        return _merge("prediction_kind", None, ev["prediction_kind"], "", 2, [str(err)])


POLICY_WORDS = {   # keywords (space-free, lower case) that must appear near the evidence for each policy
    "llm_for_predictions": ("llm", "generatif", "generative"),
    "automl": ("automl",),
    "external_data": ("eksternal", "external", "dataluar", "externaldata"),
    "pretrained_models": ("pretrained", "foundationmodel", "modelpra", "tabpfn", "bobot", "weights"),
    "manual_labeling": ("manual", "hardcod"),
}
BAN_WORDS = ("dilarang", "tidak boleh", "tidak diperbolehkan", "tidak diizinkan", "prohibited", "not allowed", "forbidden",
             "must not", "disallowed")


def _sentences(text):
    """Sentences of OCR text: a line that ends without punctuation and is followed by a capital starts a new
    sentence; other line breaks are wraps inside a sentence."""
    t = re.sub(r"(?<![.;!?,:])[ \t]*\n[ \t]*(?=[A-Z])", ". ", text)
    flat = re.sub(r"\s*\n\s*", " ", t)
    return [x for x in re.split(r"(?<=[.;!?])", flat) if x.strip()]


def _has(sent_norm, words):
    return any(approx_contains(sent_norm, norm(w)) for w in words)


COND_WORDS = ("hanya", "jika", "apabila", "asalkan", "kecuali", "only", "unless", "providedthat", "syarat")
MANUAL_PHRASES = ("hardcod", "secaramanual", "isimanual", "manualisi", "labelmanual", "manuallabel", "handlabel",
                  "mengisilabel", "memberilabel", "manualannot")


def _window_ban(text_norm, phrases, before=80, after=240):
    """PROHIBITED when a ban word lies within a window around one of the phrases (survives line and sentence
    breaks that OCR puts in the wrong place)."""
    for ph in phrases:
        start = 0
        while True:
            i = text_norm.find(ph, start)
            if i < 0:
                break
            win = text_norm[max(0, i - before): i + len(ph) + after]
            if _has(win, BAN_WORDS):
                return True
            start = i + 1
    return False


def _keyword_policy(sections_text, key):
    """PROHIBITED when a sentence has a policy keyword and a ban word; RESTRICTED when it has the keyword and a
    condition word ("hanya ... jika"); None otherwise. Comparison ignores spaces, case, punctuation and one or two
    OCR typos. Manual labeling is also searched in a window, because OCR line breaks can separate the phrase from
    the ban word."""
    restricted = False
    for sent in _sentences(sections_text):
        sn = norm(sent)
        if not _has(sn, POLICY_WORDS[key]):
            continue
        if _has(sn, BAN_WORDS):
            return "PROHIBITED"
        if any(norm(w) in sn for w in COND_WORDS):
            restricted = True
    if key == "manual_labeling" and _window_ban(norm(sections_text), MANUAL_PHRASES):
        return "PROHIBITED"
    return "RESTRICTED" if restricted else None


def trigger_sentences(text, key):
    """Clean sentences that made ``_keyword_policy`` decide for ``key`` (shown as rules)."""
    out = []
    tn = norm(text)
    for sent in _sentences(text):
        sn = norm(sent)
        hit = _has(sn, POLICY_WORDS[key]) and (_has(sn, BAN_WORDS) or any(norm(w) in sn for w in COND_WORDS))
        if key == "manual_labeling" and not hit:
            hit = any(ph in sn for ph in MANUAL_PHRASES) and _window_ban(sn, MANUAL_PHRASES)
        if hit:
            clean = " ".join(respace(sent).split())
            if rule_is_clean(clean, min_words=5):
                out.append(clean[:240])
    if key == "manual_labeling" and not out and _window_ban(tn, MANUAL_PHRASES):
        # the ban word sits in the next sentence: show the pair
        sents = [x for x in _sentences(text)]
        for i, sent in enumerate(sents):
            if any(ph in norm(sent) for ph in MANUAL_PHRASES):
                pair = " ".join(respace(" ".join(sents[i:i + 2])).split())
                if rule_is_clean(pair, min_words=5):
                    out.append(pair[:240])
                break
    return out


def quote_in_text(quote, text_norm, min_chars=10, min_share=0.7):
    """A model quote counts as proof when most of its 5-letter groups occur in the text (spaces, case,
    punctuation and OCR typos do not matter)."""
    q = norm(quote)
    if len(q) < min_chars:
        return False
    grams = [q[x:x + 5] for x in range(0, max(1, len(q) - 4))]
    return sum(g in text_norm for g in grams) / len(grams) >= min_share


POLICY_SYNONYMS = (   # (normalised word, value); checked on the space-free upper-case answer
    ("NOTALLOWED", "PROHIBITED"), ("DISALLOWED", "PROHIBITED"), ("FORBIDDEN", "PROHIBITED"), ("BANNED", "PROHIBITED"),
    ("PROHIBIT", "PROHIBITED"), ("DILARANG", "PROHIBITED"), ("TIDAKBOLEH", "PROHIBITED"), ("TIDAKDIPERBOLEHKAN", "PROHIBITED"),
    ("RESTRICT", "RESTRICTED"), ("TERBATAS", "RESTRICTED"), ("CONDITIONAL", "RESTRICTED"), ("BERSYARAT", "RESTRICTED"),
    ("ALLOW", "ALLOWED"), ("DIPERBOLEHKAN", "ALLOWED"), ("BOLEH", "ALLOWED"), ("PERMITTED", "ALLOWED"),
    ("UNKNOWN", "UNKNOWN"), ("UNSPECIFIED", "UNKNOWN"), ("UNCLEAR", "UNKNOWN"), ("NONE", "UNKNOWN"), ("NULL", "UNKNOWN"),
    ("TIDAKDISEBUT", "UNKNOWN"), ("TIDAKDIKETAHUI", "UNKNOWN"),
)


def normalize_policy_value(raw):
    """Map a model answer to ALLOWED/PROHIBITED/RESTRICTED/UNKNOWN. Anything unclear becomes UNKNOWN."""
    if isinstance(raw, dict):
        raw = raw.get("value", raw.get("status", raw.get("policy")))
    if not isinstance(raw, str):
        return "UNKNOWN"
    q = re.sub(r"[^A-Za-z]", "", raw).upper()
    if q in POLICY_VALUES:
        return q
    hits = []
    for word, value in POLICY_SYNONYMS:
        if word in q and value not in hits:
            hits.append(value)
    non_unknown = [h for h in hits if h != "UNKNOWN"]
    # "ALLOWED" is a substring of "NOTALLOWED" / "DISALLOWED": the negative reading wins
    if "PROHIBITED" in non_unknown:
        return "PROHIBITED"
    return non_unknown[0] if len(non_unknown) == 1 else "UNKNOWN"


def _text_rules(text, limit=6):
    """Clean sentences that carry a ban word; used when the model gave no usable rules."""
    out = []
    for sent in _sentences(text):
        sn = norm(sent)
        if len(sn) > 15 and _has(sn, BAN_WORDS):
            clean = " ".join(respace(sent).split())
            if rule_is_clean(clean, min_words=5):
                out.append(clean[:240])
    return out[:limit]


def sections_text(sections):
    """All text of the sections including their titles: a short wrapped line such as "Model dilarang" is taken for
    a heading by ``split_sections`` and must not get lost."""
    return "\n".join((f"{t}\n{b}" if t != "intro" else b) for t, b in sections)


def step_rules(client, sections, full_text=None):
    ctx = relevant_context(sections, ["rule", "aturan", "batas", "dilarang", "prohibited", "tidak boleh", "wajib",
                                      "llm", "automl", "external", "eksternal", "pretrained", "notebook", "manual"],
                           limit=3200)
    full = full_text if full_text else sections_text(sections)
    keys = ", ".join(f'"{k}": "..."' for k in POLICY_KEYS)
    prompt = (f"Competition text:\n{ctx}\n\n"
              f"Question: what do the rules say about these uses? For each key answer exactly one of {POLICY_VALUES}. "
              f"Use UNKNOWN when the text does not say it. For every key that is not UNKNOWN copy a short quote "
              f"(max 15 words) from the text as proof. Also list at most 6 short rules (max 25 words each) "
              f"in the language of the text.\n"
              f'Reply as {{"policies": {{{keys}}}, "proof": {{"key": "quote"}}, "rules": ["...", "..."]}}')

    def check(o):
        pol = o.get("policies")
        if not isinstance(pol, dict):
            raise StepError("'policies' must be an object")
        proof = o.get("proof")
        rules = o.get("rules")
        return pol, proof if isinstance(proof, dict) else {}, rules if isinstance(rules, list) else []

    notes = []
    try:
        (raw_pol, proof, rules), n, errs = ask(client, prompt, check)
    except StepError as err:
        # the model failed: the text itself still decides what it bans
        pol = {k: (_keyword_policy(full, k) or "UNKNOWN") for k in POLICY_KEYS}
        return (FieldResult("policies", pol, "fallback", "", 2, [str(err)]),
                FieldResult("rules", _rules_from_text(full, pol), "fallback", "", 2, [str(err)]))
    full_norm = norm(full)
    pol, source, evidence = {}, "model", []
    for k in POLICY_KEYS:
        raw = raw_pol.get(k, "UNKNOWN")
        v = normalize_policy_value(raw)
        if isinstance(raw, str) and raw.strip().upper() != v:
            evidence.append(f"{k}: answer {raw.strip()[:30]!r} read as {v}")
        kw = _keyword_policy(full, k)
        quote = proof.get(k) if isinstance(proof.get(k), str) else ""
        if v != "UNKNOWN" and kw != v and not quote_in_text(quote, full_norm):
            notes.append(f"{k}: model said {v} without a quote found in the text -> UNKNOWN")
            v = "UNKNOWN"
            source = "conflict"
        if kw == "PROHIBITED" and v != "PROHIBITED":
            if v != "UNKNOWN":
                notes.append(f"{k}: the text bans it (keyword rule); model said {v} -> PROHIBITED")
                source = "conflict"
            else:
                evidence.append(f"{k}: PROHIBITED from the text (keyword rule)")
            v = "PROHIBITED"
        elif kw == "RESTRICTED" and v in ("UNKNOWN", "ALLOWED"):
            if v == "ALLOWED":
                notes.append(f"{k}: the text allows it only under conditions; model said ALLOWED -> RESTRICTED")
                source = "conflict"
            else:
                evidence.append(f"{k}: RESTRICTED from the text (keyword rule)")
            v = "RESTRICTED"
        pol[k] = v
    kept = []
    for r in rules:
        if not isinstance(r, str) or not r.strip():
            continue
        words = re.findall(r"[A-Za-z]{4,}", r.lower())
        if words and sum(w in full_norm for w in words) / len(words) >= 0.6 and rule_is_clean(r, min_words=4):
            kept.append(" ".join(r.split())[:240])
    if len(kept) < len([r for r in rules if isinstance(r, str) and r.strip()]):
        evidence.append("rule(s) not found in the text were dropped")
    kept = _add_trigger_rules(kept, full, pol)
    return (FieldResult("policies", pol, source, "; ".join(evidence)[:400], n, errs + notes),
            FieldResult("rules", kept, "model", "", n, errs))


def _add_trigger_rules(kept, full, pol, limit=8):
    """Every policy decided from the text gets its sentence in the rule list (no duplicates)."""
    have = [norm(r) for r in kept]
    for k in POLICY_KEYS:
        if pol.get(k) in ("PROHIBITED", "RESTRICTED"):
            for sent in trigger_sentences(full, k):
                ns = norm(sent)
                if not any(ns in h or h in ns for h in have):
                    kept.append(sent)
                    have.append(ns)
    return kept[:limit]


def _rules_from_text(full, pol):
    return _add_trigger_rules(_text_rules(full), full, pol)


# ---------------------------------------------------------------- orchestration

def interpret_task(client, context_text, dm, target_values=None, sample_submission_values=None, progress=None):
    """Run every step; ``client`` needs ``chat_messages(messages) -> str``. ``client=None`` = data only."""
    say = progress or (lambda *_: None)
    sections = split_sections(context_text) if context_text.strip() else [("empty", "")]
    facts = extract_facts(context_text, dm, target_values)
    ev = data_evidence(dm, target_values, sample_submission_values)
    results = []
    if client is None:
        say("tanpa model: hanya bukti dari data dan kata kunci")
        found = facts.get("metrics") or []
        m = found[0]["metric"] if len(found) == 1 else None
        results = [_merge("task_type", None, ev["task_type"]),
                   _merge("target_column", None, ev["target_candidates"][0] if len(ev["target_candidates"]) == 1 else None),
                   _merge("id_column", None, ev["id_column"]),
                   _merge("evaluation_metric", None, m),
                   FieldResult("metric_direction", {x[0]: x[2] for x in METRICS}.get(m), "data" if m else "fallback"),
                   _merge("prediction_kind", None, ev["prediction_kind"]),
                   FieldResult("policies", {k: "UNKNOWN" for k in POLICY_KEYS}, "fallback"),
                   FieldResult("rules", [], "fallback")]
    else:
        say("langkah 1/5: jenis task")
        results.append(step_task_type(client, sections, facts, ev))
        say("langkah 2/5: kolom target dan id")
        results.extend(step_columns(client, sections, facts, dm, ev))
        say("langkah 3/5: metrik")
        results.extend(step_metric(client, sections, facts))
        say("langkah 4/5: format submission")
        results.append(step_submission(client, sections, dm, ev))
        say("langkah 5/5: aturan lomba")
        results.extend(step_rules(client, sections, context_text))
    return {"fields": {r.name: asdict(r) for r in results}, "facts": facts, "data_evidence": ev}


def needs_review(result):
    return [name for name, f in result["fields"].items()
            if f["source"] in ("conflict", "fallback", "model") and name not in ("rules",)
            and not (name == "policies" and f["source"] == "model" and not f["errors"])]
