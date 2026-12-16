"""Train one round: draw fresh examples, continue from the best adapter so far, save a new adapter."""
from __future__ import annotations

import json
import time

from .common import (POOL, best_round_info, load_state, read_jsonl, round_dir, save_state,
                     select_round_examples, tokenize_example, with_system, write_jsonl)
from .prep import load_custom


def build_round_data(cfg: dict, state: dict, n_round: int) -> tuple[list[dict], dict]:
    pool = {p.stem: read_jsonl(p) for p in sorted(POOL.glob("*.jsonl"))}
    if not pool:
        raise SystemExit("No training data yet. Run:  python -m socrates prep")
    t = cfg["train"]
    chosen, report = select_round_examples(pool, set(state["used_ids"]), cfg["mix"],
                                           t["examples_per_round"], seed=t["seed"] + n_round)
    custom = load_custom()
    if custom:
        chosen += custom * t.get("custom_repeat", 1)
        report["custom"] = {"picked": len(custom) * t.get("custom_repeat", 1), "reused": 0, "fresh_left": 0}
    return chosen, report


def run(cfg: dict, resume: bool = False) -> int:
    from .modeling import Collator, _unsloth, compute_dtype, load_trainable
    _unsloth()  # Unsloth has to be imported before transformers
    import math

    import torch
    from transformers import Trainer, TrainingArguments

    state = load_state()
    n = (max((r["round"] for r in state["rounds"]), default=0) + (0 if resume else 1)) or 1
    out = round_dir(n)
    best = best_round_info(state)
    init_adapter = round_dir(best["round"]) / "adapter" if best else None

    if resume and (out / "train.jsonl").exists():
        rows = read_jsonl(out / "train.jsonl")
        report = json.loads((out / "data_report.json").read_text())
    else:
        rows, report = build_round_data(cfg, state, n)
        write_jsonl(out / "train.jsonl", rows)
        (out / "data_report.json").write_text(json.dumps(report, indent=2))
    print(f"Round {n}: {len(rows)} examples; starting from "
          f"{'round ' + str(best['round']) if best else 'the base model'}")
    for src, r in report.items():
        note = f" ({r['reused']} reused, no fresh ones left)" if r["reused"] else ""
        print(f"  {src:>15}: {r['picked']}{note}")

    model, tok, backend = load_trainable(cfg, init_adapter)
    print(f"backend: {backend}, GPU: {torch.cuda.get_device_name(0)}")

    max_len = cfg["model"]["max_seq_len"]
    sysp = cfg.get("system_prompt")
    data, skipped = [], 0
    for r in rows:
        ex = tokenize_example(tok, with_system(r["messages"], sysp), max_len)
        if ex is None:
            skipped += 1
        else:
            data.append(ex)
    print(f"tokenized {len(data)} examples, skipped {skipped} longer than {max_len} tokens")

    t = cfg["train"]
    steps = math.ceil(len(data) / (t["batch_size"] * t["grad_accum"])) * t["epochs"]
    bf16 = compute_dtype() == torch.bfloat16
    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        per_device_train_batch_size=t["batch_size"],
        gradient_accumulation_steps=t["grad_accum"],
        num_train_epochs=t["epochs"],
        learning_rate=t["later_learning_rate"] if best else t["learning_rate"],
        warmup_steps=max(1, int(steps * t["warmup_ratio"])),
        weight_decay=t["weight_decay"],
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        bf16=bf16,
        fp16=not bf16,
        logging_steps=10,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        remove_unused_columns=False,
        report_to="none",
        seed=t["seed"],
        dataloader_num_workers=0,
    )
    trainer = Trainer(model=model, args=args, train_dataset=data, data_collator=Collator(tok.pad_token_id))
    start = time.time()
    has_ckpt = resume and any((out / "checkpoints").glob("checkpoint-*"))
    result = trainer.train(resume_from_checkpoint=True if has_ckpt else None)
    minutes = (time.time() - start) / 60

    model.save_pretrained(str(out / "adapter"))
    tok.save_pretrained(str(out / "adapter"))
    print(f"saved adapter to {out / 'adapter'} after {minutes:.0f} min, train loss {result.training_loss:.4f}")

    state = load_state()
    state["rounds"] = [r for r in state["rounds"] if r["round"] != n]
    state["rounds"].append({"round": n, "parent": best["round"] if best else None, "examples": len(data),
                            "train_loss": result.training_loss, "train_minutes": round(minutes, 1),
                            "status": "trained"})
    used = set(state["used_ids"]) | {r["id"] for r in rows if r["source"] != "custom"}
    state["used_ids"] = sorted(used)
    save_state(state)
    del model, trainer
    torch.cuda.empty_cache()
    return n

