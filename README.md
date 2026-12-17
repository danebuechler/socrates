# Socrates

Fine-tune a small open model to be a good all-round writer, in rounds, on a home PC with an
8 GB NVIDIA card, and run the result on a laptop CPU.

- **Base model:** [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base) (Apache-2.0).
- **Training:** QLoRA (4-bit base + LoRA adapter) with Unsloth, in fp16, on an RTX 2060 Super
  (8 GB). A PC with 16 GB of RAM is enough.
- **Rounds:** each round draws ~4,000 *new* examples, continues from the best adapter so far,
  and is scored on a fixed held-out set and 32 fixed writing prompts. It is kept only if it beats
  the current best (see [How a round is judged](#how-a-round-is-judged)).
- **Laptop:** each kept round is exported to a ~2.5 GB GGUF (Q4_K_M) that runs in Ollama or
  llama.cpp on the CPU.

## Results so far

Every model is scored on the same 32 writing prompts in `eval/prompts.jsonl`, with the same settings
the laptop uses (repeat penalty 1.05, room for 1,200 tokens). "Finished" counts answers that end on
their own instead of looping or running out of room; each number is one independent run of the test.

| Model | Finished | Repetition | Held-out loss (lower is better) |
|---|---|---|---|
| Original Qwen3-4B-Base | 28/32 | 11.9% | 1.831 |
| Round 1 | 32/32 | 1.1% | 1.719 |
| **Round 2 (current best)** | **32/32, 32/32, 32/32** | **0.9%** | **1.711** |

The original model's "finished" answers are misleading: it often ignores the requested length,
repeats the prompt or drifts into another language before it stops. After two rounds the model is
clean, on topic and about the right length, but its writing, especially fiction, is still fairly
generic. More rounds and your own writing in `data/custom/` are what improve that.

Run `python -m socrates table` to print this table from your own runs.

## 1. Set up the PC (once)

You need Ubuntu, or Ubuntu under WSL2 if the PC runs Windows, plus the NVIDIA driver and
about 40 GB of free disk.

<details><summary>If the PC runs Windows: set up WSL2 first</summary>

1. Install the latest NVIDIA Game Ready or Studio driver for Windows. Don't install a Linux driver inside WSL.
2. In PowerShell as admin: `wsl --install -d Ubuntu`, then reboot and create your Ubuntu user.
3. Open the Ubuntu terminal. `nvidia-smi` should list the RTX 2060 SUPER.
4. Keep the repo inside the Linux filesystem (e.g. `~/socrates`), not under `/mnt/c`, or it will be slow.
</details>

```bash
git clone git@github.com:danebuechler/socrates.git   # or the https URL
cd socrates
./setup_pc.sh
```

We recommend installing [uv](https://docs.astral.sh/uv/) first. `setup_pc.sh` then uses it with
Python 3.13 and needs no sudo, which also avoids Ubuntu's newer system Python, which Unsloth may not
support. Without uv it installs `python3-venv` and `python3-dev` with apt, which needs sudo.
Either way it creates `.venv`, installs Unsloth and the rest, then runs `python -m socrates doctor`,
which checks the GPU, packages, disk and build tools. Fix anything it marks with `!`.

**Free the GPU before training.** Training needs about 6 GB of the card's 8 GB. If something else
uses the NVIDIA card, such as Ollama with a model loaded or your monitors, a round can run out of
memory. Check with `nvidia-smi`. Running the monitors from the CPU's integrated graphics and stopping
Ollama during rounds (`sudo systemctl stop ollama`) both help.

**Optional: Claude as judge.** Off by default. To have Claude compare each round's writing against the
best so far, set `judge.enabled: true` in `configs/config.yaml` and `export ANTHROPIC_API_KEY=...` before
training. A round costs about 64 short API calls. Without it, rounds are judged on held-out loss,
finished answers and repetition.

## 2. Get the data (once, ~20 minutes)

```bash
source .venv/bin/activate
python -m socrates prep
```

This downloads these openly licensed datasets from Hugging Face and converts them to one chat format:

| Source | What it adds | License |
|---|---|---|
| databricks-dolly-15k (creative writing, brainstorming, summaries, Q&A) | human-written instructions | CC-BY-SA-3.0 |
| OpenAssistant oasst2 (English, top-ranked replies) | human-written conversation | Apache-2.0 |
| HuggingFaceH4/no_robots (generation, rewrite, summarize, brainstorm, chat) | high-quality human writing | CC-BY-NC-4.0 (personal, non-commercial use) |
| jondurbin/gutenberg-dpo (human-written chapters) | long-form fiction | CC-BY-4.0 |
| HuggingFaceTB/smoltalk: smol-rewrite and smol-summarize | emails, edits, summaries | Apache-2.0 |

It also sets aside a fixed **held-out set** that is never trained on. If one dataset fails to
download, the others still work. Change the mix in `configs/config.yaml`.

Because no_robots is CC-BY-NC-4.0, models trained with it are for personal, non-commercial use.
Drop it from `mix` if you need a model you can use commercially.

**Your own writing:** put `.jsonl` files in `data/custom/`, one example per line, either
`{"prompt": "...", "response": "..."}` or `{"messages": [...]}` (see `example.jsonl.sample`).
They go into every round, twice by default. They stay out of git unless you change `.gitignore`.

## 3. Train a round

```bash
python -m socrates round
```

One command trains, evaluates, decides and, if the round is kept, exports a GGUF to `exports/`.
On the 2060 Super a round takes about an hour: roughly 30 minutes of training, 10 of scoring and
15 to export (the first export also builds llama.cpp's quantize tool). Run it again for the next
round, as often as you like. Each round continues from the best one so far and sees fresh
examples until a source runs out.

Close big apps like a browser before a round if your PC has 16 GB of RAM or less. The export
step merges the model one piece at a time to keep RAM use to a few GB, but it still adds up.

Useful commands:

```bash
python -m socrates status          # every round: loss, finished answers, kept or rejected
python -m socrates score 0 2 --seeds 7 8   # re-run the test on the base model (0) and round 2, twice
python -m socrates table           # comparison table of every scored model, base first
python -m socrates compare 2 3     # runs/compare_002_vs_003.md, both rounds' answers side by side
python -m socrates keep 3          # override the decision and make round 3 the best
python -m socrates export 3        # rebuild the GGUF for a round
python -m socrates round --resume  # continue after a crash or power cut
```

If a round runs out of GPU memory, lower `model.max_seq_len` to 1536 or `train.batch_size` to 1
(and double `grad_accum`) in `configs/config.yaml`.

### How a round is judged

Every round is scored on:

- **Held-out loss:** how well it predicts human-written answers it has never seen (lower is better).
- **Writing samples:** answers to the 32 prompts in `eval/prompts.jsonl` (fiction, poetry, essays,
  emails, technical writing, rewrites, summaries, constraints), saved to `runs/round_NNN/samples.jsonl`.
- **Repetition and unfinished answers** in those samples.
- **Claude judge (optional, off by default):** each prompt is compared against the best round
  twice, with the order swapped, which gives a win rate.

Without the judge, a round is kept if held-out loss improves by at least 0.5%. With it, a round
is kept if it wins at least 55% of comparisons without loss getting more than 3% worse. Either way
it is rejected if repetition or unfinished answers jump, or if more than half the answers never
finish. Thresholds are in `keep_rule` in the config.

Numbers don't catch everything, so read the samples now and then, for example with
`python -m socrates compare 1 2`. If a round reads better but just misses the loss bar, keep it
yourself with `python -m socrates keep N` (round 2 above was kept this way: loss improved 0.45%).

## 4. Run it on the laptop

Copy the two newest files from `exports/` on the PC (`socrates-rNNN-Q4_K_M.gguf` and
`Modelfile-rNNN`, plus `LATEST`) to a folder on the laptop, for example with
`scp exports/* <you>@<laptop>:~/socrates-models/` or a USB stick. Then, on the laptop:

```bash
./setup_laptop.sh ~/socrates-models    # installs Ollama the first time, creates the "socrates" model
ollama run socrates --verbose
```

`--verbose` prints tokens per second. On a Ryzen 5 PRO 5650U, expect roughly 8–12 tokens per
second for a 4B Q4_K_M model. For a new round, copy the new files over and run `setup_laptop.sh`
again.

<details><summary>Using llama.cpp instead of Ollama</summary>

```bash
sudo apt install -y git cmake build-essential
git clone --depth 1 https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 4 --config Release
./build/bin/llama-cli -m ~/socrates-models/socrates-r002-Q4_K_M.gguf -t 6 -c 4096 \
  --repeat-penalty 1.05 -sys "You are Socrates, a careful and versatile writer."
```

Keep the `-j 4`: a bare `-j` starts a compiler for every file at once and can freeze a 16 GB machine.

`-t 6` uses the 6 physical cores, which is usually faster than using all 12 threads.
</details>

## Layout

```
configs/config.yaml   model, LoRA, mix, eval and keep rules
eval/prompts.jsonl    the fixed writing prompts every round is scored on
socrates/             prep, train, evaluate, export and the CLI
data/custom/          your own examples (not committed)
runs/                 per-round data, adapters, samples, metrics, state.json (not committed)
exports/              GGUF files and Modelfiles for the laptop (not committed)
```

## Why Qwen3-4B-Base

It is a plain transformer with an Apache-2.0 license, it fits QLoRA training in 8 GB, and llama.cpp
and Ollama support it fully. The newer Qwen3.5-4B-Base was ruled out for this PC. Unsloth
[recommends against 4-bit QLoRA](https://unsloth.ai/docs/models/qwen3.5/fine-tune) for Qwen3.5 and
puts its 16-bit LoRA at about 10 GB, which doesn't fit the 2060 Super. To try another model, change
`model.base`. The rest of the pipeline uses its own chat format, so it doesn't depend on the model.

One quirk: the chat format is ChatML, but every turn ends with `<|endoftext|>` instead of
`<|im_end|>`. In Qwen3-4B-Base the `<|im_end|>` token is barely trained, so a LoRA can't teach the
model to produce it, and the first trained round never stopped writing. `<|endoftext|>` is the token
the base model already ends documents with. The exported Modelfile uses the same format.
