"""Pure-Python helpers shared by every step. Nothing here imports torch, so it is easy to test."""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
POOL = DATA / "pool"
CUSTOM = DATA / "custom"
HELDOUT = DATA / "heldout.jsonl"
RUNS = ROOT / "runs"
STATE = RUNS / "state.json"
EXPORTS = ROOT / "exports"

IM_START = "<|im_start|>"
# Every turn ends with <|endoftext|>, not ChatML's <|im_end|>. In Qwen3-*Base* the <|im_end|>
# embedding is barely trained (about a third of a normal token's norm, and tied to lm_head), so a
# LoRA can't teach the model to emit it and answers never stop. <|endoftext|> is the token the base
# model already ends documents with.
END = "<|endoftext|>"

CHATML_JINJA = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|endoftext|>' + '\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


# ---------------------------------------------------------------- config / io

def load_config(path: str | Path | None = None) -> dict:
    import yaml

    path = Path(path) if path else ROOT / "configs" / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def example_id(source: str, messages: list[dict]) -> str:
    h = hashlib.sha1(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return f"{source}:{h[:16]}"


# ---------------------------------------------------------------- formatting

def with_system(messages: list[dict], system_prompt: str | None) -> list[dict]:
    """Drop any system turns from the data and put ours first, so training and inference match."""
    msgs = [m for m in messages if m["role"] != "system"]
    if system_prompt:
        msgs = [{"role": "system", "content": system_prompt.strip()}] + msgs
    return msgs


def chatml_segments(messages: list[dict], add_generation_prompt: bool = False) -> list[tuple[str, bool]]:
    """Split a conversation into (text, is_trained) pieces.

    Only assistant *content* plus its closing END token is trained; role headers, system and
    user turns are masked out. Joining the texts gives exactly the ChatML rendering.
    """
    segs: list[tuple[str, bool]] = []
    for m in messages:
        header = f"{IM_START}{m['role']}\n"
        if m["role"] == "assistant":
            segs.append((header, False))
            segs.append((m["content"] + END, True))
            segs.append(("\n", False))
        else:
            segs.append((header + m["content"] + END + "\n", False))
    if add_generation_prompt:
        segs.append((f"{IM_START}assistant\n", False))
    return segs


def render_chatml(messages: list[dict], add_generation_prompt: bool = False) -> str:
    return "".join(t for t, _ in chatml_segments(messages, add_generation_prompt))


def tokenize_example(tokenizer, messages: list[dict], max_len: int) -> dict | None:
    """Token ids + labels with everything but assistant replies masked to -100.

    Returns None when the example is too long (we skip rather than truncate, so the model
    never learns to stop mid-sentence) or when nothing is trainable.
    """
    ids: list[int] = []
    labels: list[int] = []
    for text, trained in chatml_segments(messages):
        toks = tokenizer(text, add_special_tokens=False)["input_ids"]
        ids.extend(toks)
        labels.extend(toks if trained else [-100] * len(toks))
    if len(ids) > max_len or all(l == -100 for l in labels):
        return None
    return {"input_ids": ids, "labels": labels}


# ---------------------------------------------------------------- data selection

def mix_quotas(mix: dict[str, float], available: dict[str, int], total: int) -> dict[str, int]:
    """Split `total` across sources by weight, using only sources that have data, capped by what's available."""
    weights = {k: v for k, v in mix.items() if available.get(k, 0) > 0 and v > 0}
    if not weights:
        return {}
    quotas = {k: 0 for k in weights}
    remaining = total
    active = dict(weights)
    while remaining > 0 and active:
        wsum = sum(active.values())
        given = 0
        for k, w in list(active.items()):
            share = max(1, int(remaining * w / wsum))
            room = available[k] - quotas[k]
            add = min(share, room, remaining - given)
            quotas[k] += add
            given += add
            if quotas[k] >= available[k]:
                active.pop(k)
            if given >= remaining:
                break
        if given == 0:
            break
        remaining -= given
    return quotas


def select_round_examples(pool: dict[str, list[dict]], used: set[str], mix: dict[str, float],
                          total: int, seed: int) -> tuple[list[dict], dict[str, dict]]:
    """Pick this round's examples, preferring ones no earlier round has seen.

    When a source runs out of unseen examples it falls back to seen ones, and the report says so.
    """
    rng = random.Random(seed)
    available = {k: len(v) for k, v in pool.items()}
    quotas = mix_quotas(mix, available, total)
    chosen: list[dict] = []
    report: dict[str, dict] = {}
    for src, q in quotas.items():
        rows = list(pool[src])
        rng.shuffle(rows)
        fresh = [r for r in rows if r["id"] not in used]
        seen = [r for r in rows if r["id"] in used]
        pick = fresh[:q]
        reused = 0
        if len(pick) < q:
            reused = q - len(pick)
            pick += seen[:reused]
        chosen.extend(pick)
        report[src] = {"picked": len(pick), "reused": reused, "fresh_left": max(0, len(fresh) - q)}
    rng.shuffle(chosen)
    return chosen, report


# ---------------------------------------------------------------- metrics

_WORD = re.compile(r"\w+", re.UNICODE)


def repetition_rate(text: str, n: int = 4) -> float:
    """Share of word n-grams that already appeared earlier in the same text (0 = no repeats)."""
    words = [w.lower() for w in _WORD.findall(text)]
    if len(words) <= n:
        return 0.0
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    seen, rep = set(), 0
    for g in grams:
        if g in seen:
            rep += 1
        seen.add(g)
    return rep / len(grams)


def decide_keep(new: dict, best: dict | None, rule: dict) -> tuple[bool, str]:
    """Decide whether a round beats the current best. Returns (keep, reason)."""
    if new.get("unfinished", 0.0) > rule.get("max_unfinished", 0.5):
        return False, f"{new['unfinished']:.0%} of answers never finished (limit {rule.get('max_unfinished', 0.5):.0%})"
    if best is None:
        return True, "first trained round"
    loss_new, loss_best = new["eval_loss"], best["eval_loss"]
    rel = (loss_new - loss_best) / loss_best
    rep_delta = new.get("repetition", 0.0) - best.get("repetition", 0.0)
    if rep_delta > rule["max_repetition_increase"]:
        return False, f"repetition rose by {rep_delta:.3f}"
    unf_delta = new.get("unfinished", 0.0) - best.get("unfinished", 0.0)
    if unf_delta > rule.get("max_unfinished_increase", 1.0):
        return False, f"{unf_delta:.0%} more answers ran out of room without finishing"
    win = new.get("win_rate")
    if win is not None:
        if win < rule["min_win_rate"]:
            return False, f"judge win rate {win:.0%} is below {rule['min_win_rate']:.0%}"
        if rel > rule["max_loss_increase"]:
            return False, f"won {win:.0%} but held-out loss got {rel:+.1%} worse"
        return True, f"judge win rate {win:.0%}, held-out loss {rel:+.1%}"
    if -rel >= rule["min_loss_improvement"]:
        return True, f"held-out loss {rel:+.1%} (no judge)"
    return False, f"held-out loss {rel:+.1%} is not enough of an improvement (no judge)"


# ---------------------------------------------------------------- state

def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"best_round": None, "rounds": [], "used_ids": []}


def save_state(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATE)


def round_dir(n: int) -> Path:
    return RUNS / f"round_{n:03d}"


def best_round_info(state: dict) -> dict | None:
    b = state.get("best_round")
    if b is None:
        return None
    for r in state["rounds"]:
        if r["round"] == b:
            return r
    return None
