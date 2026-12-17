import json

import jinja2

from socrates import common as C
from socrates import prep
from socrates.export import MODELFILE


class CharTok:
    """Tiny stand-in tokenizer: one token per character."""
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


MSGS = [{"role": "user", "content": "Write a haiku."}, {"role": "assistant", "content": "Leaves fall."}]


def test_render_matches_jinja_template():
    msgs = C.with_system(MSGS, "Be good.")
    ours = C.render_chatml(msgs, add_generation_prompt=False)
    theirs = jinja2.Template(C.CHATML_JINJA).render(messages=msgs, add_generation_prompt=False)
    assert ours == theirs
    gen = jinja2.Template(C.CHATML_JINJA).render(messages=msgs[:2], add_generation_prompt=True)
    assert gen == C.render_chatml(msgs[:2], add_generation_prompt=True)


def test_only_assistant_reply_is_trained():
    ex = C.tokenize_example(CharTok(), C.with_system(MSGS, "sys"), max_len=10_000)
    trained = "".join(chr(t) for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100)
    assert trained == "Leaves fall.<|endoftext|>"


def test_multi_turn_trains_every_assistant_turn():
    msgs = MSGS + [{"role": "user", "content": "Another"}, {"role": "assistant", "content": "Snow."}]
    ex = C.tokenize_example(CharTok(), msgs, 10_000)
    trained = "".join(chr(t) for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100)
    assert trained == "Leaves fall.<|endoftext|>Snow.<|endoftext|>"


def test_too_long_is_skipped_not_truncated():
    assert C.tokenize_example(CharTok(), MSGS, max_len=20) is None


def test_system_turns_are_replaced():
    msgs = [{"role": "system", "content": "old"}] + MSGS
    out = C.with_system(msgs, "new")
    assert [m["content"] for m in out if m["role"] == "system"] == ["new"]


def test_mix_quotas_respects_weights_and_caps():
    q = C.mix_quotas({"a": 0.5, "b": 0.5, "c": 0.2}, {"a": 1000, "b": 30, "c": 0}, 200)
    assert q["b"] == 30 and "c" not in q and q["a"] == 170


def _pool(src, n):
    return [{"id": f"{src}:{i}", "source": src, "messages": MSGS} for i in range(n)]


def test_select_prefers_fresh_then_reuses():
    pool = {"a": _pool("a", 10)}
    first, rep1 = C.select_round_examples(pool, set(), {"a": 1.0}, 6, seed=1)
    assert rep1["a"]["reused"] == 0
    used = {r["id"] for r in first}
    second, rep2 = C.select_round_examples(pool, used, {"a": 1.0}, 6, seed=2)
    assert rep2["a"]["reused"] == 2
    assert len({r["id"] for r in second} - used) == 4


def test_repetition_rate():
    assert C.repetition_rate("the cat sat on the mat today") == 0.0
    assert C.repetition_rate("go go go go go go go go") > 0.5


RULE = {"min_win_rate": 0.55, "max_loss_increase": 0.03, "min_loss_improvement": 0.005,
        "max_repetition_increase": 0.05, "max_unfinished_increase": 0.15}


def test_decide_keep():
    best = {"eval_loss": 1.0, "repetition": 0.02, "unfinished": 0.0}
    assert C.decide_keep({"eval_loss": 2.0}, None, RULE)[0]
    assert C.decide_keep({"eval_loss": 0.99, "repetition": 0.02}, best, RULE)[0]
    assert not C.decide_keep({"eval_loss": 0.999, "repetition": 0.02}, best, RULE)[0]
    assert C.decide_keep({"eval_loss": 1.02, "repetition": 0.02, "win_rate": 0.6}, best, RULE)[0]
    assert not C.decide_keep({"eval_loss": 0.9, "repetition": 0.02, "win_rate": 0.5}, best, RULE)[0]
    assert not C.decide_keep({"eval_loss": 1.05, "repetition": 0.02, "win_rate": 0.7}, best, RULE)[0]
    assert not C.decide_keep({"eval_loss": 0.5, "repetition": 0.2}, best, RULE)[0]
    assert not C.decide_keep({"eval_loss": 0.5, "repetition": 0.02, "unfinished": 0.3}, best, RULE)[0]


def test_converters():
    dolly = [{"instruction": "Summarize", "context": "Long text", "response": "Short.", "category": "summarization"},
             {"instruction": "x", "context": "", "response": "y", "category": "classification"}]
    spec = {"prompt_field": "instruction", "context_field": "context", "response_field": "response",
            "category_field": "category", "keep_categories": ["summarization"]}
    out = list(prep.convert_pair(dolly, spec))
    assert len(out) == 1 and out[0][1][0]["content"] == "Summarize\n\nLong text"

    oasst = [
        {"message_id": "r", "parent_id": None, "role": "prompter", "text": "Hi?", "lang": "en", "deleted": False},
        {"message_id": "a1", "parent_id": "r", "role": "assistant", "text": "worse", "lang": "en", "rank": 1},
        {"message_id": "a0", "parent_id": "r", "role": "assistant", "text": "best", "lang": "en", "rank": 0},
        {"message_id": "d", "parent_id": None, "role": "prompter", "text": "Hallo", "lang": "de"},
    ]
    out = list(prep.convert_oasst(oasst, {"lang": "en"}))
    assert out == [(None, [{"role": "user", "content": "Hi?"}, {"role": "assistant", "content": "best"}])]

    rows = [{"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                          {"role": "assistant", "content": "a"}, {"role": "user", "content": "dangling"}]}]
    out = list(prep.convert_messages(rows, {"messages_field": "messages"}))
    assert out[0][1][-1] == {"role": "assistant", "content": "a"}


def test_quality_filter():
    assert not prep._ok([{"role": "user", "content": "q"},
                         {"role": "assistant", "content": "As an AI language model, I cannot do that at all."}], 10)
    assert prep._ok([{"role": "user", "content": "q"}, {"role": "assistant", "content": "A fine long answer."}], 10)


def test_modelfile_renders():
    text = MODELFILE.format(gguf="m.gguf", system="Be good.")
    assert "{{ .System }}" in text and "{{- range .Messages }}" in text and "FROM ./m.gguf" in text


def test_eval_prompts_file():
    rows = C.read_jsonl(C.ROOT / "eval" / "prompts.jsonl")
    assert len(rows) >= 30 and len({r["id"] for r in rows}) == len(rows)


def test_config_sources_have_mix_entries():
    cfg = C.load_config()
    assert set(cfg["mix"]) <= set(cfg["sources"])
    assert abs(sum(cfg["mix"].values()) - 1.0) < 1e-6


def test_round_that_never_stops_is_rejected_even_first():
    rule = {"max_unfinished": 0.5, "max_repetition_increase": 0.05, "min_loss_improvement": 0.005}
    keep, why = C.decide_keep({"eval_loss": 1.7, "unfinished": 1.0}, None, rule)
    assert not keep and "never finished" in why
    assert C.decide_keep({"eval_loss": 1.7, "unfinished": 0.1}, None, rule)[0]
