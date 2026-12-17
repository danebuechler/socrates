# Socrates

Fine-tune a small open model to be a good all-round writer, in rounds, on a home PC with an
8 GB NVIDIA card, and run the result on a laptop CPU.

- **Base model:** [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base) (Apache-2.0).
- **Training:** QLoRA (4-bit base + LoRA adapter) with Unsloth on the RTX 2060 Super. The RX 580
  is not used; CUDA doesn't see it.
- **Rounds:** each round draws ~4,000 *new* examples, continues from the best adapter so far,
  and is scored on a fixed held-out set and 32 fixed writing prompts. It is kept only if it beats
  the current best (see [How a round is judged](#how-a-round-is-judged)).
- **Laptop:** each kept round is exported to a ~2.5 GB GGUF (Q4_K_M) that runs in Ollama or
  llama.cpp on the CPU.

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

If [uv](https://docs.astral.sh/uv/) is installed, `setup_pc.sh` uses it with Python 3.13 and needs no sudo.
Otherwise it installs the system packages with apt (needs sudo). Either way it creates `.venv`, installs Unsloth and the rest, then
runs `python -m socrates doctor`, which checks the GPU, packages, disk and build tools. Fix
anything it marks with `!`.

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
Expect roughly 1–2 hours per round on the 2060 Super, depending on example length. This is a
guess until the first run, which prints its real time. Run it again for the next round, as often
as you like. Each round sees fresh examples until a source runs out.

Useful commands:

```bash
python -m socrates score 0 2 --seeds 7 8   # run the eval prompts on the base model (0) and round 2
python -m socrates table                   # comparison table of every scored model
```


```bash
python -m socrates status          # table of every round: loss, win rate, kept or rejected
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
- **Claude judge (optional):** each prompt is compared against the best round twice, with the order
  swapped, which gives a win rate.

A round is kept if it wins at least 55% of comparisons without loss getting more than 3% worse.
Without the judge, held-out loss has to improve by at least 0.5%. Either way it is rejected if
repetition or unfinished answers jump. Thresholds are in `keep_rule` in the config. Read the
samples now and then; numbers don't catch everything.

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
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j --config Release
./build/bin/llama-cli -m ~/socrates-models/socrates-r003-Q4_K_M.gguf -t 6 -c 4096 \
  -sys "You are Socrates, a careful and versatile writer."
```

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
