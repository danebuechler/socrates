"""Download openly licensed writing datasets and turn them into one chat format.

Output:
  data/pool/<source>.jsonl   training pool, one {"id","source","category","messages"} per line
  data/heldout.jsonl         fixed held-out set for eval loss (built once, never trained on)
"""
from __future__ import annotations

import random
import re
import sys

from .common import (CUSTOM, HELDOUT, POOL, example_id, read_jsonl, write_jsonl)

BAD_PHRASES = re.compile(
    r"as an ai language model|as an ai developed|i'm sorry, but i can(?:no|')t|i cannot fulfill",
    re.IGNORECASE,
)


def _ok(messages: list[dict], min_chars: int) -> bool:
    if not messages or messages[-1]["role"] != "assistant":
        return False
    for m in messages:
        if not isinstance(m.get("content"), str) or not m["content"].strip():
            return False
    reply = messages[-1]["content"]
    return len(reply.strip()) >= min_chars and not BAD_PHRASES.search(reply)


def _clean_roles(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        role = {"human": "user", "prompter": "user", "gpt": "assistant", "bot": "assistant"}.get(m["role"], m["role"])
        if role in ("system", "user", "assistant"):
            out.append({"role": role, "content": m["content"].strip()})
    return out


def convert_pair(ds, spec):
    pf, rf = spec["prompt_field"], spec["response_field"]
    cf, catf = spec.get("context_field"), spec.get("category_field")
    keep = set(spec.get("keep_categories") or [])
    for row in ds:
        cat = row.get(catf) if catf else None
        if keep and cat not in keep:
            continue
        prompt = (row.get(pf) or "").strip()
        if cf and (row.get(cf) or "").strip():
            prompt = f"{prompt}\n\n{row[cf].strip()}"
        yield cat, [{"role": "user", "content": prompt}, {"role": "assistant", "content": (row.get(rf) or "").strip()}]


def convert_messages(ds, spec):
    mf, catf = spec.get("messages_field", "messages"), spec.get("category_field")
    keep = set(spec.get("keep_categories") or [])
    for row in ds:
        cat = row.get(catf) if catf else None
        if keep and cat not in keep:
            continue
        msgs = _clean_roles(row[mf])
        # Train on whole conversations; cut anything after the last assistant turn.
        while msgs and msgs[-1]["role"] != "assistant":
            msgs.pop()
        yield cat, msgs


def convert_oasst(ds, spec):
    """First turn of each English tree: root prompt + the top-ranked assistant reply."""
    lang = spec.get("lang", "en")
    roots, best = {}, {}
    for row in ds:
        if row.get("deleted") or row.get("lang") != lang:
            continue
        if row.get("review_result") is False:
            continue
        if row["parent_id"] is None and row["role"] == "prompter":
            roots[row["message_id"]] = row["text"]
        elif row["role"] == "assistant" and row.get("rank") == 0:
            best[row["parent_id"]] = row["text"]
    for mid, prompt in roots.items():
        if mid in best:
            yield None, [{"role": "user", "content": prompt.strip()}, {"role": "assistant", "content": best[mid].strip()}]


CONVERTERS = {"pair": convert_pair, "messages": convert_messages, "oasst": convert_oasst}


def load_source(name: str, spec: dict, min_chars: int) -> list[dict]:
    from datasets import load_dataset

    args = [spec["hf"]] + ([spec["config"]] if spec.get("config") else [])
    ds = load_dataset(*args, split=spec.get("split", "train"))
    if spec.get("max_rows") and len(ds) > spec["max_rows"]:
        ds = ds.shuffle(seed=0).select(range(spec["max_rows"]))
    rows, seen = [], set()
    for cat, msgs in CONVERTERS[spec["kind"]](ds, spec):
        if not _ok(msgs, min_chars):
            continue
        eid = example_id(name, msgs)
        if eid in seen:
            continue
        seen.add(eid)
        rows.append({"id": eid, "source": name, "category": cat, "messages": msgs})
    return rows


def load_custom(min_chars: int = 1) -> list[dict]:
    """Your own examples: data/custom/*.jsonl with {"prompt","response"} or {"messages":[...]} per line."""
    rows = []
    for path in sorted(CUSTOM.glob("*.jsonl")):
        for i, r in enumerate(read_jsonl(path)):
            if "messages" in r:
                msgs = _clean_roles(r["messages"])
            elif "prompt" in r and "response" in r:
                msgs = [{"role": "user", "content": r["prompt"].strip()},
                        {"role": "assistant", "content": r["response"].strip()}]
            else:
                print(f"  ! {path.name} line {i + 1}: needs prompt+response or messages, skipped")
                continue
            if _ok(msgs, min_chars):
                rows.append({"id": example_id("custom", msgs), "source": "custom",
                             "category": r.get("category"), "messages": msgs})
    return rows


def run(cfg: dict, only: list[str] | None = None, rebuild_heldout: bool = False) -> None:
    min_chars = cfg["data"]["min_response_chars"]
    per_src = cfg["data"]["heldout_per_source"]
    heldout = [] if rebuild_heldout or not HELDOUT.exists() else read_jsonl(HELDOUT)
    heldout_ids = {r["id"] for r in heldout}
    heldout_sources = {r["source"] for r in heldout}
    failed = []
    for name, spec in cfg["sources"].items():
        if only and name not in only:
            continue
        print(f"[{name}] loading {spec['hf']} ...", flush=True)
        try:
            rows = load_source(name, spec, min_chars)
        except Exception as e:  # keep going: one broken dataset should not stop the rest
            print(f"  ! {name} failed: {type(e).__name__}: {e}")
            failed.append(name)
            continue
        if name not in heldout_sources:
            rng = random.Random(f"heldout-{name}")
            picks = rng.sample(rows, min(per_src, len(rows) // 10))
            heldout += picks
            heldout_ids |= {r["id"] for r in picks}
        pool = [r for r in rows if r["id"] not in heldout_ids]
        n = write_jsonl(POOL / f"{name}.jsonl", pool)
        print(f"  {n} training examples")
    write_jsonl(HELDOUT, heldout)
    print(f"held-out set: {len(heldout)} examples -> {HELDOUT}")
    custom = load_custom()
    print(f"custom examples in data/custom: {len(custom)}")
    if failed:
        print(f"\nThese sources failed and were skipped: {', '.join(failed)}. "
              "Training still works with the rest; check the dataset name/fields in configs/config.yaml.")
        if len(failed) == len([s for s in cfg["sources"] if not only or s in only]):
            sys.exit(1)
