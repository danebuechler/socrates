"""Merge a round's adapter into the base model and turn it into a quantized GGUF for the laptop."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from .common import CHATML_JINJA, EXPORTS, IM_END, ROOT, round_dir

LLAMA_CPP_URL = "https://github.com/ggml-org/llama.cpp"

MODELFILE = '''FROM ./{gguf}

TEMPLATE """{{{{- if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}{{{{- range .Messages }}}}<|im_start|>{{{{ .Role }}}}
{{{{ .Content }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
"""

SYSTEM """{system}"""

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


def ensure_llama_cpp(cfg: dict) -> tuple[Path, Path]:
    """Clone and build llama.cpp's quantize tool once. Returns (convert script, llama-quantize binary)."""
    d = ROOT / cfg["export"]["llama_cpp_dir"]
    if not d.exists():
        sh(["git", "clone", "--depth", "1", LLAMA_CPP_URL, d])
    quant = next(iter(sorted(d.glob("build/bin/llama-quantize*"))), None)
    if quant is None:
        sh(["cmake", "-B", "build", "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release"], cwd=d)
        sh(["cmake", "--build", "build", "--config", "Release", "-j", "--target", "llama-quantize"], cwd=d)
        quant = next(iter(sorted(d.glob("build/bin/llama-quantize*"))))
    return d / "convert_hf_to_gguf.py", quant


def merge(cfg: dict, n: int) -> Path:
    """Base model in 16-bit on the CPU + adapter, merged and saved. Needs about 10 GB of free RAM."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rd = round_dir(n)
    out = rd / "merged"
    if (out / "config.json").exists():
        return out
    print(f"Merging round {n} adapter into {cfg['model']['base']} ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(cfg["model"]["base"], dtype=torch.float16,
                                                device_map={"": "cpu"}, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(base, str(rd / "adapter")).merge_and_unload()
    tok = AutoTokenizer.from_pretrained(cfg["model"]["base"])
    tok.chat_template = CHATML_JINJA
    tok.eos_token = IM_END
    model.generation_config.eos_token_id = tok.convert_tokens_to_ids(IM_END)
    model.save_pretrained(str(out), safe_serialization=True)
    tok.save_pretrained(str(out))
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
