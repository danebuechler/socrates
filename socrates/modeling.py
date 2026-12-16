"""Model loading for training and evaluation. Uses Unsloth when installed, plain transformers+peft otherwise."""
from __future__ import annotations

from pathlib import Path

from .common import CHATML_JINJA, IM_END


def _unsloth():
    try:
        import unsloth  # noqa: F401  (must be imported before transformers to patch it)
        from unsloth import FastLanguageModel
        return FastLanguageModel
    except Exception:
        return None


def compute_dtype():
    import torch
    # Turing cards (RTX 20xx, compute 7.5) report bf16 as "supported" through slow emulation,
    # and Unsloth picks fp16 for them. Only use bf16 on Ampere (compute 8.0) or newer.
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def prepare_tokenizer(tok):
    tok.chat_template = CHATML_JINJA
    tok.eos_token = IM_END
    if tok.pad_token is None or tok.pad_token == IM_END:
        tok.pad_token = "<|endoftext|>"
    return tok


def load_trainable(cfg: dict, init_adapter: Path | None = None):
    """4-bit base + fresh LoRA, optionally initialised from an earlier round's adapter."""
    m, l = cfg["model"], cfg["lora"]
    FLM = _unsloth()
    if FLM is not None:
        model, tok = FLM.from_pretrained(model_name=m["base"], max_seq_length=m["max_seq_len"],
                                         dtype=None, load_in_4bit=True)
        model = FLM.get_peft_model(model, r=l["r"], lora_alpha=l["alpha"], lora_dropout=l["dropout"],
                                   target_modules=l["target_modules"], bias="none",
                                   use_gradient_checkpointing="unsloth", random_state=cfg["train"]["seed"])
        backend = "unsloth"
    else:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=compute_dtype())
        model = AutoModelForCausalLM.from_pretrained(m["base"], quantization_config=bnb, device_map={"": 0},
                                                     dtype=compute_dtype())
        tok = AutoTokenizer.from_pretrained(m["base"])
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model = get_peft_model(model, LoraConfig(r=l["r"], lora_alpha=l["alpha"], lora_dropout=l["dropout"],
                                                 target_modules=l["target_modules"], bias="none",
                                                 task_type="CAUSAL_LM"))
        backend = "transformers"
        del torch
    if init_adapter is not None:
        load_adapter_weights(model, init_adapter)
    return model, prepare_tokenizer(tok), backend


def load_adapter_weights(model, adapter_dir: Path) -> None:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    weights = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    result = set_peft_model_state_dict(model, weights)
    unexpected = getattr(result, "unexpected_keys", None)
    if unexpected:
        raise RuntimeError(f"adapter from {adapter_dir} did not fit this model: {unexpected[:5]} ...")
    print(f"continuing from adapter {adapter_dir}")


def load_for_inference(cfg: dict, adapter_dir: Path | None):
    """4-bit base with an adapter applied, ready for generate() and loss."""
    m = cfg["model"]
    FLM = _unsloth()
    if FLM is not None:
        model, tok = FLM.from_pretrained(model_name=str(adapter_dir) if adapter_dir else m["base"],
                                         max_seq_length=m["max_seq_len"], dtype=None, load_in_4bit=True)
        FLM.for_inference(model)
    else:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=compute_dtype())
        model = AutoModelForCausalLM.from_pretrained(m["base"], quantization_config=bnb, device_map={"": 0},
                                                     dtype=compute_dtype())
        tok = AutoTokenizer.from_pretrained(m["base"])
        if adapter_dir:
            model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    return model, prepare_tokenizer(tok)


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch

        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            labels[i, :k] = torch.tensor(b["labels"])
            mask[i, :k] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}
