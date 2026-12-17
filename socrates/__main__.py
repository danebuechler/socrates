"""Socrates command line.

  python -m socrates doctor          check GPU, packages and disk before the first run
  python -m socrates prep            download and convert the writing datasets
  python -m socrates round           train a round, score it, keep it if it beats the best, export it
  python -m socrates status          table of all rounds
  python -m socrates compare A B     write a side-by-side Markdown file of two rounds' samples
  python -m socrates keep N          make round N the best (manual override)
  python -m socrates export [N]      build the GGUF for round N (default: best)
  python -m socrates train | eval N  run one step on its own
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys

from .common import ROOT, RUNS, best_round_info, decide_keep, load_config, load_state, save_state


def cmd_doctor(cfg, args):
    ok = True
    print(f"python {sys.version.split()[0]}")
    try:
        import torch
        print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                print(f"  cuda:{i} {p.name}, {p.total_memory / 2**30:.1f} GB, compute {p.major}.{p.minor}")
            from .modeling import compute_dtype
            print(f"  training dtype: {str(compute_dtype()).split('.')[-1]} (fp16 on RTX 20xx, bf16 on RTX 30xx and newer)")
        else:
            ok = False
            print("  ! CUDA not available. Check the NVIDIA driver (nvidia-smi) and that torch is a CUDA build.")
    except ImportError:
        ok = False
        print("  ! torch not installed")
    for pkg in ["unsloth", "transformers", "peft", "bitsandbytes", "datasets", "accelerate", "anthropic"]:
        try:
            mod = __import__(pkg)
            print(f"{pkg} {getattr(mod, '__version__', '?')}")
        except Exception as e:
            note = " (optional: only for the Claude judge)" if pkg == "anthropic" else \
                   " (optional: falls back to plain transformers, slower and uses more memory)" if pkg == "unsloth" else ""
            if not note:
                ok = False
            print(f"  {'!' if not note else '-'} {pkg} unavailable: {type(e).__name__}{note}")
    from .evaluate import judge_available
    print(f"judge: {judge_available(cfg)[1]}")
    free = shutil.disk_usage(ROOT).free / 1e9
    print(f"free disk: {free:.0f} GB" + ("  ! want at least 40 GB" if free < 40 else ""))
    for tool in ["git", "cmake"]:
        print(f"{tool}: {'found' if shutil.which(tool) else '! missing (needed for the GGUF export)'}")
    print("\nAll good." if ok else "\nFix the lines marked ! first.")


def cmd_prep(cfg, args):
    from .prep import run
    run(cfg, only=args.only, rebuild_heldout=args.rebuild_heldout)


def cmd_train(cfg, args):
    from .train import run
    run(cfg, resume=args.resume)


def finish_round(cfg, n, metrics):
    state = load_state()
    best = best_round_info(state)
    best_metrics = None
    if best:
        p = RUNS / f"round_{best['round']:03d}" / "metrics.json"
        best_metrics = json.loads(p.read_text()) if p.exists() else None
    keep, reason = decide_keep(metrics, best_metrics, cfg["keep_rule"])
    for r in state["rounds"]:
        if r["round"] == n:
            r.update({k: v for k, v in metrics.items() if k != "round"})
            r["status"] = "kept" if keep else "rejected"
            r["reason"] = reason
    if keep:
        state["best_round"] = n
    save_state(state)
    verdict = "KEPT, now the best round" if keep else f"REJECTED, round {best['round']} stays the best"
    print(f"\nRound {n}: {verdict} ({reason})")
    return keep


def cmd_round(cfg, args):
    from .evaluate import run as evaluate
    from .train import run as train

    n = train(cfg, resume=args.resume)
    state = load_state()
    best = best_round_info(state)
    metrics = evaluate(cfg, n, best["round"] if best else None)
    if finish_round(cfg, n, metrics) and cfg["export"]["auto_export"] and not args.no_export:
        # A fresh process, so the RAM held by training and eval is returned before the merge.
        import subprocess
        import sys
        subprocess.run([sys.executable, "-m", "socrates", "export", str(n)], check=True)
    if not args.keep_rejected and load_state()["best_round"] != n:
        # Rejected adapters are small, but checkpoints are not.
        shutil.rmtree(RUNS / f"round_{n:03d}" / "checkpoints", ignore_errors=True)


def cmd_status(cfg, args):
    state = load_state()
    if not state["rounds"]:
        print("No rounds yet. Start with:  python -m socrates round")
        return
    print(f"{'round':>5} {'from':>5} {'examples':>8} {'loss':>7} {'win':>5} {'repeat':>6} {'mins':>5}  status")
    for r in sorted(state["rounds"], key=lambda r: r["round"]):
        win = f"{r['win_rate']:.0%}" if r.get("win_rate") is not None else "-"
        loss = f"{r['eval_loss']:.4f}" if "eval_loss" in r else "-"
        rep = f"{r['repetition']:.3f}" if "repetition" in r else "-"
        star = " *" if r["round"] == state["best_round"] else ""
        print(f"{r['round']:>5} {r.get('parent') or '-':>5} {r['examples']:>8} {loss:>7} {win:>5} {rep:>6} "
              f"{r.get('train_minutes', 0):>5.0f}  {r['status']}{star}  {r.get('reason', '')}")
    print(f"\nbest round: {state['best_round']}   examples seen so far: {len(state['used_ids'])}")


def cmd_compare(cfg, args):
    from .evaluate import side_by_side
    side_by_side(args.a, args.b, RUNS / f"compare_{args.a:03d}_vs_{args.b:03d}.md")


def cmd_keep(cfg, args):
    state = load_state()
    if not any(r["round"] == args.n for r in state["rounds"]):
        sys.exit(f"no round {args.n}")
    state["best_round"] = args.n
    for r in state["rounds"]:
        if r["round"] == args.n:
            r["status"], r["reason"] = "kept", "kept by hand"
    save_state(state)
    print(f"round {args.n} is now the best. Export it with:  python -m socrates export {args.n}")


def cmd_score(cfg, args):
    from .evaluate import score_model, score_table
    for n in args.rounds:
        score_model(cfg, n, args.seeds)
    print()
    print(score_table())


def cmd_table(cfg, args):
    from .evaluate import score_table
    print(score_table())


def cmd_export(cfg, args):
    from .export import run
    n = args.n or load_state()["best_round"]
    if n is None:
        sys.exit("no kept round yet")
    run(cfg, n, keep_merged=args.keep_merged)


def main(argv=None):
    p = argparse.ArgumentParser(prog="socrates", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor").set_defaults(fn=cmd_doctor)
    s = sub.add_parser("prep")
    s.add_argument("--only", nargs="*")
    s.add_argument("--rebuild-heldout", action="store_true",
                   help="rebuild the held-out set (makes loss incomparable with earlier rounds)")
    s.set_defaults(fn=cmd_prep)
    s = sub.add_parser("train")
    s.add_argument("--resume", action="store_true", help="continue the last round after a crash")
    s.set_defaults(fn=cmd_train)
    s = sub.add_parser("eval")
    s.add_argument("n", type=int)
    s.set_defaults(fn=lambda c, a: finish_round(c, a.n, _eval(c, a)))
    s = sub.add_parser("round")
    s.add_argument("--resume", action="store_true")
    s.add_argument("--no-export", action="store_true")
    s.add_argument("--keep-rejected", action="store_true", help="keep checkpoints of rejected rounds")
    s.set_defaults(fn=cmd_round)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    s = sub.add_parser("compare")
    s.add_argument("a", type=int)
    s.add_argument("b", type=int)
    s.set_defaults(fn=cmd_compare)
    s = sub.add_parser("keep")
    s.add_argument("n", type=int)
    s.set_defaults(fn=cmd_keep)
    s = sub.add_parser("score", help="score rounds (0 = the base model) on the eval prompts, once per seed")
    s.add_argument("rounds", type=int, nargs="+")
    s.add_argument("--seeds", type=int, nargs="+", default=[7, 8])
    s.set_defaults(fn=cmd_score)
    sub.add_parser("table", help="comparison table of every scored model").set_defaults(fn=cmd_table)
    s = sub.add_parser("export")
    s.add_argument("n", type=int, nargs="?")
    s.add_argument("--keep-merged", action="store_true")
    s.set_defaults(fn=cmd_export)
    args = p.parse_args(argv)
    args.fn(load_config(args.config), args)


def _eval(cfg, args):
    from .evaluate import run
    state = load_state()
    best = best_round_info(state)
    against = best["round"] if best and best["round"] != args.n else None
    return run(cfg, args.n, against)


if __name__ == "__main__":
    main()
