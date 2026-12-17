"""Merge a round's adapter into the base model and turn it into a quantized GGUF for the laptop."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from .common import CHATML_JINJA, END, EXPORTS, ROOT, round_dir

LLAMA_CPP_URL = "https://github.com/ggml-org/llama.cpp"
LLAMA_CPP_REF = "e31e6819bec09ae00af5a2a25ea3d90ba03bd36c"  # 2026-12-16, used for round 1 and 2 exports

MODELFILE = '''FROM ./{gguf}

TEMPLATE """{{{{- if .System }}}}<|im_start|>system
{{{{ .System }}}}<|endoftext|>
{{{{ end }}}}{{{{- range .Messages }}}}<|im_start|>{{{{ .Role }}}}
{{{{ .Content }}}}<|endoftext|>
{{{{ end }}}}<|im_start|>assistant
"""

SYSTEM """{system}"""

PARAMETER stop "<|endoftext|>"
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
PARAMETER temperature 0.8
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.05
PARAMETER num_ctx 4096
'''


def sh(cmd: list[str], cwd: Path | None = None) -> None:
    print("$", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def build_jobs() -> int:
    """Parallel compile jobs that fit in RAM. A bare `-j` starts one compiler per file at once and
    filled 14 GB of RAM on the training PC, which froze it."""
    import os
    try:
        avail_kb = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
        by_ram = max(1, int(avail_kb / 1024 / 1024 // 1.5))  # ~1.5 GB per C++ compiler, to be safe
    except Exception:
        by_ram = 2
    return max(1, min(os.cpu_count() or 2, by_ram, 8))


def ensure_llama_cpp(cfg: dict) -> tuple[Path, Path]:
    """Clone and build llama.cpp's quantize tool once. Returns (convert script, llama-quantize binary)."""
    d = ROOT / cfg["export"]["llama_cpp_dir"]
    if not d.exists():
        # Pinned to a commit known to work here, rather than whatever is on master today: its
        # convert script runs with this venv's Python, so an unreviewed update would run too.
        ref = cfg["export"].get("llama_cpp_ref", LLAMA_CPP_REF)
        d.mkdir(parents=True)
        sh(["git", "init", "-q"], cwd=d)
        sh(["git", "remote", "add", "origin", LLAMA_CPP_URL], cwd=d)
        sh(["git", "fetch", "--depth", "1", "origin", ref], cwd=d)
        sh(["git", "checkout", "-q", "FETCH_HEAD"], cwd=d)
    quant = next(iter(sorted(d.glob("build/bin/llama-quantize*"))), None)
    if quant is None:
        sh(["cmake", "-B", "build", "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release"], cwd=d)
        sh(["cmake", "--build", "build", "--config", "Release", "-j", str(build_jobs()),
            "--target", "llama-quantize"], cwd=d)
        quant = next(iter(sorted(d.glob("build/bin/llama-quantize*"))))
    return d / "convert_hf_to_gguf.py", quant


def _lora_pairs(adapter_dir: Path) -> tuple[dict, float]:
    """{base weight name: (A, B)} from a PEFT adapter, plus its scale (alpha / r)."""
    from safetensors.torch import load_file

    acfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    if acfg.get("use_rslora") or acfg.get("use_dora"):
        raise RuntimeError("the low-memory merge supports plain LoRA only (no rsLoRA or DoRA)")
    scale = acfg["lora_alpha"] / acfg["r"]
    pairs: dict[str, list] = {}
    for k, v in load_file(str(adapter_dir / "adapter_model.safetensors")).items():
        # base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight -> model.layers.0.self_attn.q_proj.weight
        for tag, i in ((".lora_A.weight", 0), (".lora_B.weight", 1)):
            if k.endswith(tag):
                name = k.removeprefix("base_model.model.")[: -len(tag)] + ".weight"
                pairs.setdefault(name, [None, None])[i] = v
    bad = [k for k, (a, b) in pairs.items() if a is None or b is None]
    if bad:
        raise RuntimeError(f"incomplete LoRA pairs in {adapter_dir}: {bad[:3]}")
    return pairs, scale


def merge(cfg: dict, n: int) -> Path:
    """Fold a round's LoRA into the base weights one safetensors shard at a time.

    Peak RAM is about one shard (a few GB) instead of the whole 16-bit model (~8 GB), so it works
    on a 16 GB PC with a browser open.
    """
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    rd = round_dir(n)
    out = rd / "merged"
    if (out / "config.json").exists():
        return out
    print(f"Merging round {n} adapter into {cfg['model']['base']} (shard by shard) ...", flush=True)
    src = Path(snapshot_download(cfg["model"]["base"],
                                 allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"]))
    pairs, scale = _lora_pairs(rd / "adapter")
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    for shard in sorted(src.glob("*.safetensors")):
        tensors = {}
        with safe_open(str(shard), "pt") as f:
            for k in f.keys():
                w = f.get_tensor(k)
                if k in pairs:
                    a, b = pairs[k]
                    w = (w.float() + scale * (b.float() @ a.float())).to(w.dtype)
                    done.add(k)
                tensors[k] = w.contiguous()
            meta = f.metadata() or {"format": "pt"}
        save_file(tensors, str(out / shard.name), metadata=meta)
        print(f"  {shard.name}: {len(tensors)} tensors", flush=True)
        del tensors
    missing = set(pairs) - done
    if missing:
        raise RuntimeError(f"{len(missing)} LoRA weights had no matching base weight, e.g. {sorted(missing)[:3]}")
    for extra in src.iterdir():
        if extra.suffix != ".safetensors" and extra.is_file():
            shutil.copy(extra, out / extra.name)
    tok = AutoTokenizer.from_pretrained(str(src))
    tok.chat_template = CHATML_JINJA
    tok.eos_token = END
    tok.save_pretrained(str(out))
    gen = out / "generation_config.json"
    g = json.loads(gen.read_text()) if gen.exists() else {}
    g["eos_token_id"] = tok.convert_tokens_to_ids(END)
    gen.write_text(json.dumps(g, indent=2))
    del torch
    return out


def run(cfg: dict, n: int, keep_merged: bool = False) -> Path:
    convert, quant = ensure_llama_cpp(cfg)
    merged = merge(cfg, n)
    EXPORTS.mkdir(exist_ok=True)
    qname = cfg["export"]["quant"]
    f16 = EXPORTS / f"socrates-r{n:03d}-f16.gguf"
    final = EXPORTS / f"socrates-r{n:03d}-{qname}.gguf"
    sh([sys.executable, convert, merged, "--outtype", "f16", "--outfile", f16])
    sh([quant, f16, final, qname])
    f16.unlink(missing_ok=True)
    if not keep_merged:
        shutil.rmtree(merged, ignore_errors=True)
    mf = EXPORTS / f"Modelfile-r{n:03d}"
    mf.write_text(MODELFILE.format(gguf=final.name, system=cfg["system_prompt"].strip()))
    (EXPORTS / "LATEST").write_text(f"{final.name}\n{mf.name}\n")
    size = final.stat().st_size / 1e9
    print(f"\nExported {final} ({size:.1f} GB) and {mf}")
    print("Copy both files to the laptop, then:  ollama create socrates -f " + mf.name)
    return final
