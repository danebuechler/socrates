"""Score a round: held-out loss, writing samples on fixed prompts, repetition, optional Claude judge."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

from .common import (END, HELDOUT, ROOT, RUNS, read_jsonl, render_chatml, repetition_rate, round_dir,
                     tokenize_example, with_system, write_jsonl)


def heldout_loss(model, tok, cfg) -> float:
    import torch

    rows = read_jsonl(HELDOUT)
    sysp, max_len = cfg.get("system_prompt"), cfg["model"]["max_seq_len"]
    total, count = 0.0, 0
    with torch.no_grad():
        for r in rows:
            ex = tokenize_example(tok, with_system(r["messages"], sysp), max_len)
            if ex is None:
                continue
            ids = torch.tensor([ex["input_ids"]], device=model.device)
            labels = torch.tensor([ex["labels"]], device=model.device)
            n_tok = sum(1 for l in ex["labels"][1:] if l != -100)
            out = model(input_ids=ids, labels=labels)
            total += out.loss.float().item() * n_tok
            count += n_tok
    return total / max(count, 1)


def generate_samples(model, tok, cfg, seed: int | None = None) -> list[dict]:
    import torch

    e = dict(cfg["eval"])
    if seed is not None:
        e["seed"] = seed
    prompts = read_jsonl(ROOT / e["prompts"])
    sysp = cfg.get("system_prompt")
    tok.padding_side = "left"
    end_id = tok.convert_tokens_to_ids(END)
    torch.manual_seed(e["seed"])
    random.seed(e["seed"])
    out = []
    bs = e["gen_batch_size"]
    for i in range(0, len(prompts), bs):
        batch = prompts[i:i + bs]
        texts = [render_chatml(with_system([{"role": "user", "content": p["prompt"]}], sysp), True) for p in batch]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=e["max_new_tokens"], do_sample=True,
                                 temperature=e["temperature"], top_p=e["top_p"],
                                 repetition_penalty=e.get("repetition_penalty", 1.0),
                                 eos_token_id=end_id, pad_token_id=tok.pad_token_id)
        for p, g in zip(batch, gen):
            new = g[enc["input_ids"].shape[1]:]
            finished = bool((new == end_id).any())
            text = tok.decode(new, skip_special_tokens=True).strip()
            out.append({"id": p["id"], "category": p["category"], "prompt": p["prompt"],
                        "output": text, "finished": finished})
        print(f"  generated {min(i + bs, len(prompts))}/{len(prompts)}", flush=True)
    tok.padding_side = "right"
    return out


# ------------------------------------------------------------------ judge

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "winner": {"type": "string", "enum": ["A", "B", "tie"]},
        "reason": {"type": "string"},
    },
    "required": ["winner", "reason"],
    "additionalProperties": False,
}

JUDGE_PROMPT = """You are judging two responses to the same writing request.

Judge which one is the better piece of writing *for this request*: does it do what was asked
(format, length, audience, tone), is it clear, specific and well-structured, and is the prose
good rather than generic? Penalise padding, repetition, cliché and responses that stop abruptly.
Ignore which one is longer unless length was part of the request.

<request>
{prompt}
</request>

<response_A>
{a}
</response_A>

<response_B>
{b}
</response_B>

Give the winner as "A", "B" or "tie", with a one-sentence reason."""


def judge_available(cfg) -> tuple[bool, str]:
    if not cfg.get("judge", {}).get("enabled"):
        return False, "judge disabled in config"
    try:
        import anthropic
        client = anthropic.Anthropic()
        if not (client.api_key or client.auth_token):
            return False, "no Claude credentials (ANTHROPIC_API_KEY)"
    except ImportError:
        return False, "anthropic package not installed"
    except Exception as e:
        return False, f"no Claude credentials ({type(e).__name__})"
    return True, "ok"


def _judge_once(client, cfg, prompt, a, b) -> str:
    j = cfg["judge"]
    resp = client.beta.messages.create(
        model=j["model"],
        max_tokens=4000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": j.get("effort", "low"),
                       "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(prompt=prompt, a=a, b=b)}],
    )
    if resp.stop_reason == "refusal":
        return "tie"
    text = next(bl.text for bl in resp.content if bl.type == "text")
    return json.loads(text)["winner"]


def judge_against(cfg, new: list[dict], old: list[dict]) -> dict:
    """Compare each prompt twice with the order swapped, so position bias cancels out."""
    import anthropic

    client = anthropic.Anthropic()
    old_by_id = {s["id"]: s for s in old}
    score, n, details = 0.0, 0, []
    fails = 0  # failures before any comparison worked
    for s in new:
        o = old_by_id.get(s["id"])
        if not o:
            continue
        try:
            w1 = _judge_once(client, cfg, s["prompt"], s["output"], o["output"])  # new is A
            w2 = _judge_once(client, cfg, s["prompt"], o["output"], s["output"])  # new is B
        except Exception as e:  # noqa: BLE001  (auth problems surface as TypeError, not APIError)
            print(f"  judge error on {s['id']}: {type(e).__name__}: {str(e)[:200]}")
            if n == 0 and len(details) == 0:
                fails += 1
                if fails >= 2:
                    print("  the judge isn't working (no Claude credentials?); skipping it for this round")
                    return {"win_rate": None, "comparisons": 0, "details": [], "error": str(e)[:300]}
            continue
        pts = {"A": 1.0, "tie": 0.5, "B": 0.0}[w1] + {"B": 1.0, "tie": 0.5, "A": 0.0}[w2]
        score += pts
        n += 2
        details.append({"id": s["id"], "new_as_A": w1, "new_as_B": w2})
    return {"win_rate": score / n if n else None, "comparisons": n, "details": details}


# ------------------------------------------------------------------ main

def run(cfg: dict, n: int, against: int | None) -> dict:
    from .modeling import _unsloth, load_for_inference
    _unsloth()
    import torch

    rd = round_dir(n)
    model, tok = load_for_inference(cfg, rd / "adapter")
    print(f"Round {n}: held-out loss ...", flush=True)
    loss = heldout_loss(model, tok, cfg)
    print(f"  loss {loss:.4f} (perplexity {math.exp(loss):.2f})")
    print("Writing samples for the fixed eval prompts ...", flush=True)
    samples = generate_samples(model, tok, cfg)
    write_jsonl(rd / "samples.jsonl", samples)
    _save_score(cfg, n, cfg["eval"]["seed"], loss, samples)
    del model
    torch.cuda.empty_cache()

    rep = sum(repetition_rate(s["output"]) for s in samples) / len(samples)
    unfinished = sum(1 for s in samples if not s["finished"]) / len(samples)
    metrics = {"round": n, "eval_loss": loss, "repetition": rep, "unfinished": unfinished}
    print(f"  repetition {rep:.3f}, unfinished {unfinished:.0%}")

    if against is not None:
        ok, why = judge_available(cfg)
        old_path = round_dir(against) / "samples.jsonl"
        if ok and old_path.exists():
            print(f"Judging round {n} against round {against} with {cfg['judge']['model']} ...", flush=True)
            j = judge_against(cfg, samples, read_jsonl(old_path))
            metrics["win_rate"] = j["win_rate"]
            metrics["judged_against"] = against
            (rd / "judge.json").write_text(json.dumps(j, indent=2))
            if j["win_rate"] is not None:
                print(f"  win rate vs round {against}: {j['win_rate']:.0%} over {j['comparisons']} comparisons")
        else:
            print(f"  no judge ({why}); deciding on held-out loss and repetition only")
    (rd / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def side_by_side(a: int, b: int, path: Path) -> None:
    """Write a Markdown file with two rounds' answers next to each other, for reading by hand."""
    sa = {s["id"]: s for s in read_jsonl(round_dir(a) / "samples.jsonl")}
    sb = read_jsonl(round_dir(b) / "samples.jsonl")
    lines = [f"# Round {a} vs round {b}\n"]
    for s in sb:
        o = sa.get(s["id"])
        if not o:
            continue
        lines += [f"## {s['id']} ({s['category']})\n", f"> {s['prompt'][:600]}\n",
                  f"### Round {a}\n", o["output"] + "\n", f"### Round {b}\n", s["output"] + "\n", "---\n"]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {path}")


# ------------------------------------------------------------------ scoring any model (0 = the base)

SCORES = RUNS / "scores"


def _save_score(cfg: dict, n: int, seed: int, loss: float, samples: list[dict]) -> dict:
    r = {"round": n, "seed": seed, "eval_loss": loss,
         "finished": sum(1 for s in samples if s["finished"]), "total": len(samples),
         "repetition": sum(repetition_rate(s["output"]) for s in samples) / len(samples),
         "max_new_tokens": cfg["eval"]["max_new_tokens"],
         "missed": [s["id"] for s in samples if not s["finished"]]}
    SCORES.mkdir(parents=True, exist_ok=True)
    write_jsonl(SCORES / f"r{n:03d}_s{seed}_samples.jsonl", samples)
    (SCORES / f"r{n:03d}_s{seed}.json").write_text(json.dumps(r, indent=2))
    return r


def score_model(cfg: dict, n: int, seeds: list[int]) -> list[dict]:
    """Score round n (0 = the untouched base model) with the current eval settings, once per seed.

    Results go to runs/scores/, so every model in the comparison table is measured the same way.
    """
    from .modeling import _unsloth, load_for_inference
    _unsloth()
    import torch

    model, tok = load_for_inference(cfg, round_dir(n) / "adapter" if n else None)
    name = "base" if n == 0 else f"round {n}"
    loss = heldout_loss(model, tok, cfg)
    print(f"{name}: held-out loss {loss:.4f}", flush=True)
    out = []
    for seed in seeds:
        samples = generate_samples(model, tok, cfg, seed=seed)
        r = _save_score(cfg, n, seed, loss, samples)
        print(f"  seed {seed}: finished {r['finished']}/{r['total']}, repetition {r['repetition']:.3f}, "
              f"missed {r['missed']}", flush=True)
        out.append(r)
    del model
    torch.cuda.empty_cache()
    return out


def score_table() -> str:
    """Markdown table of every scored model, base first."""
    from .common import load_state

    state = load_state()
    by_round: dict[int, list[dict]] = {}
    for f in sorted(SCORES.glob("r*_s*.json")):
        r = json.loads(f.read_text())
        by_round.setdefault(r["round"], []).append(r)
    info = {r["round"]: r for r in state["rounds"]}
    rows = ["| Model | Finished (per test run) | Repetition | Held-out loss | Judge win vs previous best | Kept |",
            "|---|---|---|---|---|---|"]
    for n in sorted(by_round):
        rs = sorted(by_round[n], key=lambda r: r["seed"])
        fin = ", ".join(f"{r['finished']}/{r['total']}" for r in rs)
        rep = sum(r["repetition"] for r in rs) / len(rs)
        i = info.get(n, {})
        win = f"{i['win_rate']:.0%}" if i.get("win_rate") is not None else "-"
        kept = "-" if n == 0 else ("best" if state.get("best_round") == n else i.get("status", "?"))
        name = "Original Qwen3-4B-Base" if n == 0 else f"Round {n}"
        rows.append(f"| {name} | {fin} | {rep:.1%} | {rs[0]['eval_loss']:.3f} | {win} | {kept} |")
    return "\n".join(rows)
