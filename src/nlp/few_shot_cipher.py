"""Learn how a cipher machine works from a few example sentences, then encode a new one.

    python -m src.nlp.few_shot_cipher train --train train.csv --output runs/cipher
    python -m src.nlp.few_shot_cipher predict --run runs/cipher --train train.csv --test test.csv --sample sample_submission.csv --output submission.csv

Made for ARKAVIDIA task 3. Every ``task_id`` is one machine with its own rules, so
the rules cannot be stored in the weights. A small Transformer, trained from
scratch, reads the examples of a machine and continues them:

    ^ nipu > nihu | kelit > clis | ^ ... ^ gikat > ?

Each word is directly followed by its cipher, so the model can follow the memory
of the machine from word to word. During training every sentence is predicted
from the sentences before it, in a new random order each time. For a query the
ciphers of all words are generated in turn with beam search, and the two most
probable ciphers of the last word are the answer. No pretrained model is used.

Some machines are kept out of the training to measure Accuracy@2. An interrupted
run continues where it was saved when the same command is started again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.nlp.fold_finetune import read_table
from src.vision.fold_finetune import _device, write_submission

PAD, BOS, SEP, END, FIRST = 0, 1, 2, 3, 4
LETTERS = "abcdefghijklmnopqrstuvwxyz"
VOCABULARY = FIRST + len(LETTERS)
FREE = -1                           # in a plan: here the model writes a cipher
VOWELS, CONSONANTS = "aeiou", "ptkbdgmnslrwyh"
OTHERS = "".join(c for c in LETTERS if c not in VOWELS + CONSONANTS)      # only in ciphers


@dataclass(frozen=True)
class CipherConfig:
    width: int = 256
    layers: int = 6
    heads: int = 8
    dropout: float = 0.0
    epochs: int = 30
    batch_size: int = 16            # machines
    rate: float = 6e-4
    weight_decay: float = 0.05
    warmup: float = 0.03
    max_support: int = 12           # examples shown before a sentence
    relabel: float = 0.0            # share of machines whose letters are swapped, see relabel_table
    holdout: int = 400              # machines for validation
    seed: int = 42

    def __post_init__(self):
        if self.width % self.heads or (self.width // self.heads) % 2:
            raise ValueError("width / heads must be a whole, even number.")
        if min(self.epochs, self.batch_size, self.max_support, self.holdout, self.layers) < 1:
            raise ValueError("epochs, batch_size, max_support, holdout and layers must be at least 1.")
        if not 0 <= self.relabel <= 1:
            raise ValueError("relabel must be between 0 and 1.")


# ---------------------------------------------------------------------- data

def split_pair(source, cipher):
    """Words of a sentence and their ciphers, or None when the numbers of words differ."""
    words = source.split()
    # Double spaces are either layout or a word without a cipher; the number of words decides.
    for parts in (cipher.split(), cipher.strip("\r\n").split(" ")):
        if words and len(parts) == len(words):
            return words, parts
    return None


def _check_letters(words, where):
    strange = sorted(set("".join(words)) - set(LETTERS))
    if strange:
        raise ValueError(f"Only the letters a to z are supported, found {strange[:5]} in {where}.")


def _need(frame, columns, path):
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"No column {missing} in {path}; it has {list(frame.columns)}.")


def _examples(frame, path, log):
    machines, skipped = defaultdict(list), []
    for machine, row, source, cipher in zip(frame["task_id"], frame["row_id"], frame["input"], frame["output"]):
        pair = split_pair(source, cipher)
        if pair is None:
            skipped.append(row)
            continue
        _check_letters([*pair[0], *pair[1]], f"{path}, row {row}")
        machines[machine].append(pair)
    if skipped:
        log(f"WARNING: left out {len(skipped)} rows of {path} whose cipher has another number of words, "
            f"e.g. {skipped[:3]}")
    return dict(machines)


def read_train(path, log=print):
    """{task_id: [(words, ciphers), ...]}"""
    frame = read_table(path)            # keeps words such as "nan" and "null"
    _need(frame, ["task_id", "row_id", "input", "output"], path)
    machines = _examples(frame, path, log)
    if not machines:
        raise ValueError(f"No usable rows in {path}.")
    return machines


def read_test(path, train, log=print):
    """[(row_id, examples, words)]; the examples of a known machine come from ``train``."""
    frame = read_table(path)
    _need(frame, ["task_id", "row_id", "role", "input", "output"], path)
    strange = sorted(set(frame["role"]) - {"support", "query"})
    if strange:
        raise ValueError(f"Unknown role {strange[:3]} in {path}.")
    given = _examples(frame[frame["role"] == "support"], path, log)
    queries = []
    for _, row in frame[frame["role"] == "query"].iterrows():
        examples = given.get(row["task_id"], []) + train.get(row["task_id"], [])
        words = row["input"].split()
        if not examples or not words:
            raise ValueError(f"No examples or no sentence for {row['row_id']}.")
        _check_letters(words, f"{path}, row {row['row_id']}")
        queries.append((row["row_id"], examples, words))
    ids = [q[0] for q in queries]
    if len(set(ids)) != len(ids):
        raise ValueError(f"The row_id of the queries in {path} are not unique.")
    return queries


# -------------------------------------------------------------------- tokens

def _ids(word):
    return [FIRST + ord(c) - 97 for c in word]


def _word(tokens):
    return "".join(LETTERS[t - FIRST] for t in tokens)


def encode(pair):
    """(tokens, side) of an example; side is 1 for what the machine prints."""
    tokens, side = [BOS], [0]
    for word, cipher in zip(*pair):
        a, b = [*_ids(word), SEP], [*_ids(cipher), END]
        tokens += a + b
        side += [0] * len(a) + [1] * len(b)
    return np.array(tokens, np.int64), np.array(side, np.int64)


def join(examples):
    return tuple(np.concatenate(part) for part in zip(*examples))


def relabel_table(rng):
    """Swap letters inside their group, the same way in sentences and ciphers.

    This invents machines. It helps when the organizers' machines have no
    preference for certain letters, and harms otherwise: compare the validation.
    """
    table = np.arange(VOCABULARY)
    for group in (VOWELS, CONSONANTS, OTHERS):
        ids = np.array(_ids(group))
        table[ids] = rng.permutation(ids)
    return table


def _batch(rows, device, left=False):
    import torch
    size = max(len(tokens) for tokens, _ in rows)
    tokens, side = np.zeros((len(rows), size), np.int64), np.zeros((len(rows), size), np.int64)
    for i, (t, s) in enumerate(rows):
        where = slice(size - len(t), size) if left else slice(0, len(t))
        tokens[i, where], side[i, where] = t, s
    return torch.from_numpy(tokens).to(device), torch.from_numpy(side).to(device)


# --------------------------------------------------------------------- model

def build_model(config):
    """Decoder-only Transformer over letters with rotary positions."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    head = config.width // config.heads

    def rotate(x, positions):
        """x: [..., length, head]"""
        rate = 10000 ** (-torch.arange(0, head, 2, device=x.device).float() / head)
        angle = positions[:, None].float() * rate
        cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1, self.norm2 = nn.LayerNorm(config.width), nn.LayerNorm(config.width)
            self.qkv = nn.Linear(config.width, 3 * config.width, bias=False)
            self.out = nn.Linear(config.width, config.width, bias=False)
            self.mlp = nn.Sequential(nn.Linear(config.width, 4 * config.width), nn.GELU(),
                                     nn.Linear(4 * config.width, config.width))
            self.drop = nn.Dropout(config.dropout)

        def split(self, x, positions):
            q, k, v = self.qkv(self.norm1(x)).unflatten(-1, (3, config.heads, head)).unbind(-3)
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))        # [rows, heads, length, head]
            return rotate(q, positions), rotate(k, positions), v

        def forward(self, x, positions, mask):
            q, k, v = self.split(x, positions)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
            x = x + self.drop(self.out(y.transpose(1, 2).flatten(2)))
            return x + self.drop(self.mlp(self.norm2(x))), (k, v)

        def step(self, x, position, prompt, mask, past):
            """One more token for every beam. The beams of a row share the keys of its prompt."""
            q, k, v = self.split(x, position)                       # length = beams, all at one position
            past = [torch.cat((old, new.unsqueeze(3)), 3) for old, new in zip(past, (k, v))]
            shared = (q @ prompt[0].transpose(-1, -2)).masked_fill(~mask, -torch.inf)
            own = (q.unsqueeze(3) @ past[0].transpose(-1, -2)).squeeze(3)
            weight = (torch.cat((shared, own), -1).float() / math.sqrt(head)).softmax(-1).to(q.dtype)
            a, b = weight.split((shared.shape[-1], own.shape[-1]), -1)
            y = a @ prompt[1] + (b.unsqueeze(3) @ past[1]).squeeze(3)
            x = x + self.out(y.transpose(1, 2).flatten(2))
            return x + self.mlp(self.norm2(x)), past

    class CipherModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.token, self.side = nn.Embedding(VOCABULARY, config.width), nn.Embedding(2, config.width)
            self.blocks = nn.ModuleList(Block() for _ in range(config.layers))
            self.norm = nn.LayerNorm(config.width)
            self.head = nn.Linear(config.width, VOCABULARY, bias=False)
            for name, p in self.named_parameters():
                if p.dim() == 2:
                    last = name.endswith(("out.weight", "mlp.2.weight"))
                    nn.init.normal_(p, std=0.02 / (math.sqrt(2 * config.layers) if last else 1))

        def forward(self, tokens, side, mask=None):
            """(hidden states, keys and values per block); ``mask`` only for rows padded on the left."""
            x, kept = self.token(tokens) + self.side(side), []
            positions = torch.arange(tokens.shape[1], device=tokens.device)
            for block in self.blocks:
                x, keys = block(x, positions, mask)
                kept.append(keys)
            return self.norm(x), kept

    return CipherModel()


def _autocast(device):
    import torch
    cuda = str(device).startswith("cuda")
    kind = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    return torch.autocast("cuda" if cuda else "cpu", kind if cuda else None, enabled=cuda), cuda and kind == torch.float16


def _loss(model, tokens, side):
    """Mean loss over the letters and ends of the ciphers."""
    import torch.nn.functional as F
    hidden, _ = model(tokens[:, :-1], side[:, :-1])
    chosen = side[:, 1:] == 1
    return F.cross_entropy(model.head(hidden[chosen]).float(), tokens[:, 1:][chosen])


# -------------------------------------------------------------------- search

def _plan_row(words):
    plan = []
    for word in words:
        plan += [*_ids(word), SEP, FREE]
    return plan


def search(model, cases, beams, device):
    """For every (examples, words): {cipher of the last word: probability}.

    ``examples`` are encoded. The given words are fed in; only their ciphers are chosen.
    """
    import torch
    start = np.array([BOS]), np.array([0])
    tokens, side = _batch([join([*examples, start]) for examples, _ in cases], device, left=True)
    plans = [_plan_row(words) for _, words in cases]
    plan = torch.zeros(len(cases), max(map(len, plans)) + 1, dtype=torch.long, device=device)     # ends with PAD
    for i, p in enumerate(plans):
        plan[i, :len(p)] = torch.tensor(p)
    # A cipher that is much longer than its word is not finished in time and gives no answer.
    limit = max(sum(2 * len(w) + 6 for w in words) + len(p) for (_, words), p in zip(cases, plans))
    rows, length = tokens.shape
    real = tokens != PAD
    triangle = torch.ones(length, length, dtype=torch.bool, device=device).tril()
    mask = triangle & real[:, None] | torch.eye(length, dtype=torch.bool, device=device)
    allowed = torch.zeros(VOCABULARY, dtype=torch.bool, device=device)
    allowed[END:] = True
    with torch.inference_mode(), _autocast(device)[0]:
        _, prompt = model(tokens, side, mask[:, None])
        real = real[:, None, None]
        empty = prompt[0][0].new_zeros(rows, model.blocks[0].qkv.out_features // 3 // prompt[0][0].shape[-1],
                                       beams, 0, prompt[0][0].shape[-1])
        past = [[empty, empty] for _ in model.blocks]
        logits = torch.zeros(rows, beams, VOCABULARY, device=device)           # the first token is given
        score = torch.full((rows, beams), -torch.inf, device=device)
        score[:, 0] = 0
        at = torch.zeros(rows, beams, dtype=torch.long, device=device)
        history = torch.zeros(rows, beams, 0, dtype=torch.long, device=device)
        for t in range(limit):
            due = plan.gather(1, at)
            if not ((due != PAD) & score.isfinite()).any():
                break
            free = due == FREE
            choice = logits.float().masked_fill(~allowed, -torch.inf).log_softmax(-1)
            given = torch.full_like(choice, -torch.inf).scatter(2, due.clamp(min=0)[..., None], 0.0)
            total = score[..., None] + torch.where(free[..., None], choice, given)
            score, best = total.flatten(1).topk(beams)
            parent, token = best // VOCABULARY, best % VOCABULARY
            due, free = due.gather(1, parent), free.gather(1, parent)
            moves = torch.where(free, token == END, due != PAD)
            at = at.gather(1, parent) + moves
            at = at.clamp(max=plan.shape[1] - 1)
            history = torch.cat((history.gather(1, parent[..., None].expand_as(history)), token[..., None]), 2)
            x = model.token(token) + model.side(free.long())
            position = torch.tensor([length + t], device=device).expand(beams)
            for i, block in enumerate(model.blocks):
                index = parent[:, None, :, None, None].expand(-1, past[i][0].shape[1], -1, t, past[i][0].shape[-1])
                kept = [p.gather(2, index) for p in past[i]]
                x, past[i] = block.step(x, position, prompt[i], real, kept)
            logits = model.head(model.norm(x))
    done = (plan.gather(1, at) == PAD) & score.isfinite()
    result = []
    for i in range(rows):
        found = Counter()
        for b in range(beams):
            if done[i, b]:
                line = [v for v in history[i, b].tolist() if v != PAD]
                last = len(line) - 1 - line[::-1].index(SEP)
                cipher = _word(line[last + 1:-1])
                if cipher:
                    found[cipher] += math.exp(score[i, b].item())
        result.append(found)
    return result


# ------------------------------------------------------------------ baseline

def baseline(examples, words):
    """Two guesses without a model: the ciphers seen for the word, else the usual cipher of each letter."""
    seen, letters = Counter(), defaultdict(Counter)
    for sources, ciphers in examples:
        for word, cipher in zip(sources, ciphers):
            if word == words[-1] and cipher:
                seen[cipher] += 1
            if len(word) == len(cipher):
                for a, b in zip(word, cipher):
                    letters[a][b] += 1
    spelled = "".join(letters[c].most_common(1)[0][0] if letters[c] else c for c in words[-1])
    return list(dict.fromkeys([*(w for w, _ in seen.most_common(2)), spelled]))[:2]


# ------------------------------------------------------------------- predict

def answer(model, cases, config, device, orders=4, beams=4, batch_size=32, log=print):
    """Two guesses with their probabilities for every (examples, words).

    Each query is answered ``orders`` times with the examples in another order; the probabilities are averaged.
    """
    model.eval()
    rng = np.random.default_rng(config.seed)
    jobs = []
    for i, (examples, words) in enumerate(cases):
        coded = [encode(e) for e in examples]
        for _ in range(orders):
            chosen = rng.permutation(len(coded))[:config.max_support]
            jobs.append((i, [coded[j] for j in chosen], words))
    jobs.sort(key=lambda job: sum(len(t) for t, _ in job[1]))           # little padding
    totals, shown = [Counter() for _ in cases], time.monotonic()
    for start in range(0, len(jobs), batch_size):
        part = jobs[start:start + batch_size]
        for (i, _, _), found in zip(part, search(model, [job[1:] for job in part], beams, device)):
            for cipher, p in found.items():
                totals[i][cipher] += p / orders
        if time.monotonic() - shown > 30:
            shown = time.monotonic()
            log(f"  {min(start + batch_size, len(jobs))}/{len(jobs)} sequences decoded")
    result = []
    for (examples, words), found in zip(cases, totals):
        guesses = found.most_common(2)
        for word in [*baseline(examples, words), words[-1]]:        # only when the search gave fewer than two
            if len(guesses) < 2 and word not in dict(guesses):
                guesses.append((word, 0.0))
        guesses += guesses[:2 - len(guesses)]
        result.append(guesses)
    return result


def accuracy_at_2(truth, guesses):
    return float(np.mean([y.strip() in [g.strip() for g in pair] for y, pair in zip(truth, guesses)]))


def validation_cases(machines, names, kind):
    """[(examples, words)] and the ciphers of the last words, shaped like the queries of the test file.

    The organizers' last word never occurs in the examples of its machine; other sentences are too easy.
    The last five sentences of a machine are the shorter ones, like the queries.
    """
    cases, truth = [], []
    for name in names:
        rows = machines[name]
        for i in range(max(0, len(rows) - 5), len(rows)):
            words, ciphers = rows[i]
            if kind == "new_machine":
                examples = rows[:min(6, len(rows) - 5)]
            else:
                examples = rows[:i] + rows[i + 1:]
            if examples and ciphers[-1] and not any(words[-1] in known for known, _ in examples):
                cases.append((examples, words))
                truth.append(ciphers[-1])
    return cases, truth


def validate(model, machines, names, config, device, orders=4, beams=4, batch_size=32, log=print):
    """Accuracy@2 on machines the model never saw, for both kinds of test machines."""
    report = {}
    for kind in ("new_machine", "train_machine"):
        cases, truth = validation_cases(machines, names, kind)
        if not cases:
            log(f"{kind}: no sentence resembles a query, not measured")
            continue
        found = answer(model, cases, config, device, orders, beams, batch_size, log)
        words = [[w for w, _ in pair] for pair in found]
        simple = [baseline(*case) for case in cases]
        support = max(len(examples) for examples, _ in cases)
        report[kind] = {"examples": support, "queries": len(cases), "accuracy_at_2": accuracy_at_2(truth, words),
                        "accuracy_at_1": accuracy_at_2(truth, [w[:1] for w in words]),
                        "baseline_accuracy_at_2": accuracy_at_2(truth, simple)}
        log(f"{kind} ({support} examples, {len(cases)} queries): Accuracy@2 {report[kind]['accuracy_at_2']:.4f}, "
            f"first guess {report[kind]['accuracy_at_1']:.4f}, baseline {report[kind]['baseline_accuracy_at_2']:.4f}")
    return report


# --------------------------------------------------------------------- train

def _save(data, path):
    import torch
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)             # a crash while writing leaves the old file


def held_out(machines, config):
    """Names of the validation machines; always the same for the same data and seed."""
    names = sorted(machines)
    return [names[i] for i in np.random.default_rng(config.seed).permutation(len(names))[:config.holdout]]


def _prepare(train, output, config, log):
    """The machines and the names of the held-out ones."""
    machines = read_train(train, log)
    content = hashlib.sha256(json.dumps(machines, sort_keys=True).encode()).hexdigest()
    settings = {"config": asdict(config), "content": content}
    path = output / "settings.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"{output} holds a run with other settings or data; use a new folder.")
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f"The output folder is not empty: {output}")
    if len(machines) <= config.holdout:
        raise ValueError(f"{len(machines)} machines are too few to hold out {config.holdout}.")
    output.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return machines, held_out(machines, config)


def run_train(train, output, config=None, device="auto", save_minutes=10, log=print):
    import torch

    config, output, device = config or CipherConfig(), Path(output), _device(device)
    machines, held = _prepare(train, output, config, log)
    if (output / "report.json").exists():
        log(f"Already finished: {output}")
        return json.loads((output / "report.json").read_text(encoding="utf-8"))
    hidden = set(held)
    coded = [[encode(pair) for pair in rows] for name, rows in sorted(machines.items()) if name not in hidden]
    torch.manual_seed(config.seed)
    model = build_model(config).to(device)
    size = sum(p.numel() for p in model.parameters())
    log(f"{len(coded)} machines for training, {len(held)} for validation; {size / 1e6:.1f} million weights; {device}")
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": config.weight_decay},
                                   {"params": other, "weight_decay": 0.0}], lr=config.rate, betas=(0.9, 0.98))
    per_epoch = math.ceil(len(coded) / config.batch_size)
    steps = config.epochs * per_epoch
    warm = max(1, round(steps * config.warmup))
    autocast, scale = _autocast(device)
    scaler = torch.amp.GradScaler("cuda", enabled=scale)
    step, path = 0, output / "last.pt"
    if path.exists():
        state = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        step = state["step"]
        log(f"Continuing at step {step}/{steps}")

    def save():
        _save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "scaler": scaler.state_dict(), "step": step}, path)

    check = [join([encode(p) for p in machines[name]][:config.max_support + 1]) for name in held]
    epoch_order, order, losses = None, None, []
    begun, first, saved = time.monotonic(), step, time.monotonic()
    model.train()
    while step < steps:
        epoch = step // per_epoch
        if epoch != epoch_order:
            order, epoch_order = np.random.default_rng((config.seed, epoch)).permutation(len(coded)), epoch
        # Drawn from the step number, so a continued run sees the same batches.
        rng = np.random.default_rng((config.seed, 1, step))
        rows = []
        for m in order[step % per_epoch * config.batch_size:][:config.batch_size]:
            chosen = rng.permutation(len(coded[m]))[:config.max_support + 1]
            tokens, side = join([coded[m][i] for i in chosen])
            rows.append((relabel_table(rng)[tokens] if rng.random() < config.relabel else tokens, side))
        tokens, side = _batch(rows, device)
        rate = config.rate * min((step + 1) / warm, 0.5 + 0.5 * math.cos(math.pi * step / steps))
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        with autocast:
            loss = _loss(model, tokens, side)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.detach())
        step += 1
        if step == first + 100 and step < steps:
            log(f"About {(time.monotonic() - begun) / 100 * (steps - step) / 60:.0f} minutes for the remaining "
                f"{steps - step} steps")
        if step % per_epoch == 0:
            model.eval()
            with torch.inference_mode(), autocast:
                held_loss = np.mean([_loss(model, *_batch(check[i:i + config.batch_size], device)).item()
                                     for i in range(0, len(check), config.batch_size)])
            model.train()
            log(f"Epoch {step // per_epoch}/{config.epochs}  loss {torch.stack(losses).mean().item():.4f}  "
                f"validation loss {held_loss:.4f}")
            if not math.isfinite(held_loss):
                raise RuntimeError("The loss is no longer a number; start a new run with a lower --rate.")
            losses = []
        if step % per_epoch == 0 or time.monotonic() - saved > save_minutes * 60:
            save()
            saved = time.monotonic()
    report = {"validation": validate(model, machines, held, config, device, log=log), "weights": size}
    _save({k: v.cpu() for k, v in model.state_dict().items()}, output / "model.pt")
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")       # last: a finished run
    path.unlink()                       # the optimizer is only needed to continue
    return report


def load_run(run, device="auto"):
    """(model, config) of a finished run."""
    import torch
    run, device = Path(run), _device(device)
    if not (run / "report.json").exists():
        raise FileNotFoundError(f"No finished run in {run}; start the train command again to continue it.")
    config = CipherConfig(**json.loads((run / "settings.json").read_text(encoding="utf-8"))["config"])
    model = build_model(config)
    model.load_state_dict(torch.load(run / "model.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval(), config


def submission_table(ids, guesses, sample=None):
    """row_id, pred_1, pred_2, in the order of the sample when given."""
    import pandas as pd
    columns = ["row_id", "pred_1", "pred_2"]
    table = pd.DataFrame([[i, *[w for w, _ in pair]] for i, pair in zip(ids, guesses)], columns=columns)
    if sample is not None:
        frame = read_table(sample)
        _need(frame, columns, sample)
        if len(frame) != len(ids) or set(frame["row_id"]) != set(ids):
            raise ValueError(f"The row_id of {sample} ({len(frame)}) are not those of the queries ({len(ids)}).")
        table = table.set_index("row_id").loc[frame["row_id"]].reset_index()
    if (table[columns[1:]] == "").any(axis=None):
        raise ValueError("A guess is empty.")
    return table


def run_predict(run, train, test, output, sample=None, device="auto", orders=8, beams=4, batch_size=32, log=print):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"The file exists already: {output}")
    if min(orders, beams, batch_size) < 1:
        raise ValueError("orders, beams and batch_size must be at least 1.")
    device = _device(device)
    queries = read_test(test, read_train(train, log), log)
    ids = [q[0] for q in queries]
    submission_table(ids, [[("a", 0), ("a", 0)]] * len(ids), sample)        # fail before the long part
    model, config = load_run(run, device)
    log(f"{len(ids)} queries, each with {orders} orders of the examples")
    guesses = answer(model, [q[1:] for q in queries], config, device, orders, beams, batch_size, log)
    write_submission(submission_table(ids, guesses, sample), output)
    log(f"Submission: {output}")
    return {i: pair for i, pair in zip(ids, guesses)}


# ----------------------------------------------------------------------- CLI

def main(argv=None):
    d = CipherConfig()
    p = argparse.ArgumentParser(prog="python -m src.nlp.few_shot_cipher", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = p.add_subparsers(dest="step", required=True)
    t = steps.add_parser("train", help="train the model and measure it on held-out machines")
    t.add_argument("--train", required=True, help="table with task_id, row_id, input and output")
    t.add_argument("--output", required=True, help="new folder, or an interrupted run")
    for name, kind, text in (("epochs", int, None), ("batch-size", int, "machines per step; smaller if the memory is full"),
                             ("width", int, None), ("layers", int, None), ("heads", int, None),
                             ("dropout", float, None), ("rate", float, "learning rate"),
                             ("relabel", float, "share of machines with swapped letters, 0 to 1"),
                             ("holdout", int, "machines for validation"), ("seed", int, None)):
        t.add_argument(f"--{name}", type=kind, default=getattr(d, name.replace("-", "_")), help=text)
    q = steps.add_parser("predict", help="write a submission with two guesses")
    q.add_argument("--run", required=True, help="output folder of train")
    q.add_argument("--train", required=True, help="has the examples of the TR machines")
    q.add_argument("--test", required=True)
    q.add_argument("--sample", help="sample submission of the organizers")
    q.add_argument("--output", required=True, help="new CSV file")
    q.add_argument("--orders", type=int, default=8, help="orders of the examples to average")
    q.add_argument("--beams", type=int, default=4)
    q.add_argument("--batch-size", type=int, default=32)
    for c in (t, q):
        c.add_argument("--device", default="auto")
    a = p.parse_args(argv)
    try:
        if a.step == "train":
            run_train(a.train, a.output, CipherConfig(
                width=a.width, layers=a.layers, heads=a.heads, dropout=a.dropout, epochs=a.epochs,
                batch_size=a.batch_size, rate=a.rate, relabel=a.relabel, holdout=a.holdout, seed=a.seed), a.device)
        else:
            run_predict(a.run, a.train, a.test, a.output, a.sample, a.device, a.orders, a.beams, a.batch_size)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    from src.run_log import tracker
    sys.exit(tracker.run("src.nlp.few_shot_cipher", main))
