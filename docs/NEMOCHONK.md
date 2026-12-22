# Mistral 5 Nano (NemoChonk) in this fork

This fork runs Mistral 5 Nano Preview (GGUF architecture `nemochonk`: NemoChonk-Nano-95B-A7B) on an engine of its own,
made for a PC whose GPUs do not hold the whole model: the experts used most sit on the GPUs, the others in RAM, where
the CPU computes them. Upstream Lamina has another engine for the same model, which splits whole layers over the GPUs.
Its files are in the tree and are not built.

[SETUP.md](SETUP.md#mistral-5-nano) and [COMPARISON.md](COMPARISON.md#mistral-5-nano) describe upstream's engine. For a
build of this fork, this page is the one that holds.

## Where it comes from

- **Khoa1661-TDK** wrote the engine and offered it to upstream as
  [pull request 57](https://github.com/eddoursul/Lamina/pull/57), which was closed unmerged. Most of the code in
  `src/nemochonk/nemo_*` is theirs, and so is the shipped expert ranking, `nemochonk-nano-mix50.prof`.
- **Alesha** ([alesha-pro/Strata](https://github.com/alesha-pro/Strata), MIT) wrote the dense path for Q8_0 weights
  that this fork ported into it.
- **This fork** added the MXFP4 expert kernels, the prompt kernel for Alesha's layout, the AVX-512 CPU kernel, learned
  placement, and the connection to the server's prompt cache.
- **Upstream Lamina** gives the server, the chat form, the tokenizer and the shared kernels.

## Running it

```json
{
  "model": "D:/models/NemoChonk-Nano-95B-A7B-MXFP4_MOE-00001-of-00002.gguf",
  "model_name": "nemochonk-nano-mxfp4",
  "gpu": ["RTX 3090", "RTX 5070 Ti"],
  "args": {
    "max-context": 262144,
    "kv": "fp8",
    "drafts-per-step": 1
  },
  "sampling": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005},
  "expert_profile_save": "D:/models/nemochonk-mxfp4-learned.bin",
  "port": 8080
}
```

`lamina check --config FILE` says what goes where without loading the model.
[examples/nemochonk-nano-iq3_xxs.json](../examples/nemochonk-nano-iq3_xxs.json) is the same for an IQ3_XXS file, and the
preset `lamina serve -m` takes for this model.

- **Files.** MXFP4_MOE (MXFP4 experts, Q8_0 the rest) and IQ3_XXS are the ones it is used with. Others are not tested.
- **GPUs.** One or two. The first holds the dense weights, the context and the experts used most, the second the next
  ones. Further cards are not used.
- **RAM.** The experts the GPUs do not hold. At 262,144 tokens of context an RTX 3090 and an RTX 5070 Ti hold 9,394 of
  MXFP4_MOE's 14,336 experts (29.2 GiB), and 4,942 (15.4 GiB) stay in RAM.
- **Pictures** need the model's projector (`mmproj-*.gguf`) and a `vision` section in the config. The image encoder keeps
  no VRAM: for each new picture it borrows the end of the first GPU's experts, the least used ones there, which are
  copied back from RAM after it. That copy stays in RAM, at the loan's size (about 2 GB for a Q8_0 projector).
  [Below](#pictures) is the section.

### Options

| Option | Default | What it does |
| --- | --- | --- |
| `--max-context N` | 262144 | The context in tokens. It is allocated at the start, so a longer one leaves less VRAM for experts. |
| `--kv fp16\|fp8` | `fp16`; the preset `fp8` | The K/V cache's format (`q8_0` is `fp8`). |
| `--drafts-per-step N` | 3; the preset 1 | Drafts from the file's MTP block, 0 to 3. Two were no faster than one here. |
| `--pool-workers N` | 0: half the logical processors | The CPU's threads for the experts in RAM (`--cpu-threads` too). |
| `--expert-profile FILE` | `nemochonk-nano-mix50.prof` | The ranking the GPUs are filled from. |
| `--expert-vram GIB` | all that is free | The most VRAM the first GPU gives to experts. |
| `expert_profile_save`, `expert_profile_save_every` | off with a config; 1 minute | Learned placement, below. |
| `--ram-experts cpu` | `cpu` | Who computes the experts in RAM while it generates. `gpu` is upstream's way, and is refused here. |

The engine ignores options it does not know, without a message. Upstream's `--draft-vocab`, `--drafter`,
`--layer-split` and `clocks=` do nothing for this model here.

### Pictures

```json
"vision": {
  "mmproj": "D:/models/mmproj-NemoChonk-Nano-95B-A7B-Q8_0.gguf",
  "gpu": true,
  "lend": true
}
```

`tools/mmproj_q8.py` makes a Q8_0 projector of a BF16 one, for a smaller loan. A picture takes up to 3,025 tokens. Without
`"lend"` the encoder keeps its VRAM, which moves experts to RAM. The loan is on the first GPU only.

### Thinking levels

The template has three levels, and none that turns thinking off:

| A request's `reasoning_effort` | The model gets |
| --- | --- |
| `none`, `off`, `low` | low |
| `medium`, `high`, nothing | high |
| `xhigh`, `max` | max |

## Learned placement

With `expert_profile_save` naming a file, the engine counts how often each expert is picked, for prompts and answers
apart, and saves the counts between requests, at most once a minute (`expert_profile_save_every`), and at exit. The
next start ranks the experts by those counts together with the shipped ranking, and fills the GPUs in that order.

- Nothing moves while the server runs: what it learned takes effect at the next start.
- The file holds counts only: no text and no token ids. It belongs to one model file. Another model's is neither used
  nor overwritten.
- Without a file yet, or without the key, placement is the usual one.

The parts are in `include/lamina/core/expert_placement.hpp`, for other engines to use. The Qwen models on
Flash-Next's path record and place through the same two keys with code of their own
([SETUP.md](SETUP.md#the-config)).

## How it runs

- **Dense weights.** Where all of a block's dense matrices are Q8_0 they are stored row by row, and projections that
  share an input run in one launch. A kernel of its own reads that layout for prompts. Other files keep the tile layout.
- **Experts on the GPUs** run where they are, on the first or the second card.
- **Experts in RAM** are computed on the CPU. For MXFP4 on a CPU with AVX-512, one read of an expert's weights serves up
  to eight tokens, with ggml's results bit for bit. That helps prompts. A single generated token gains nothing from it.
- **Prompt cache.** A follow-up reads only what is new, and conversations another one replaces are parked in RAM
  (`--conversation-cache-mib`) and resumed from there ([USING.md](USING.md#the-prompt-cache)). With
  `--conversation-spill-dir` they are saved to disk too, after each answer and at the end, and a restart continues them
  ([CONVERSATION-CACHE.md](CONVERSATION-CACHE.md)). `--conversation-spill-mib` is the most they take there, by default
  32 GiB or a quarter of the disk's free space, whichever is less.

Switches for finding a fault, set in the environment before the start:

| Variable | Effect |
| --- | --- |
| `LAMINA_NEMO_Q8_ROWS=0` | The tile layout for dense Q8_0 weights, as before the port. |
| `LAMINA_NEMO_CPU_MXFP4=0` | ggml's CPU code for MXFP4 experts. |
| `LAMINA_NEMO_PROF=1` | The log shows where each generated token's time goes. |

## Measured

One PC, 2026-12-21: RTX 3090 (24 GB) and RTX 5070 Ti (16 GB), both on 8 PCIe lanes, Ryzen 9 9950X3D, 192 GB
DDR5-5800, Windows 11. A Heretic finetune's MXFP4_MOE file, fp8 K/V, one draft a step, temperature 0, through the server's API. Each number is the median of six runs over two loads of the model, in tokens per second. Rows of different steps
are not comparable: the tests and contexts differ.

| Step | Context | Generation | 4K prompt, repeated text | 4K prompt, code |
| --- | --- | --- | --- | --- |
| Dense path (Alesha's), off to on | 8K | 102.2 -> 131.6 | 2,313 -> 2,218 | |
| Prompt kernel for it, before to after | 8K | 132.6 -> 132.7 | 2,216 -> 2,388 | |
| AVX-512 CPU kernel, off to on | 262K | 123.5 -> 124.3 | 2,288 -> 2,582 | 2,453 -> 2,518 |
| Merge of upstream `f1d00956`, before to after | 262K | 125.0 -> 123.7 | 2,596 -> 2,604 | 2,526 -> 2,526 |
| Learned placement, off to on | 262K | 123.3 -> 128.5 | 2,601 -> 2,622 | 2,513 -> 2,618 |

- The dense path alone made prompts about 4% slower. The prompt kernel after it more than made up for that.
- The learned placement came from recorded chats, not from the test's texts. A short compile overlapped one of the two
  learned loads. The undisturbed pair gives 123.8 -> 128.9 for generation. How much it helps depends on how much a PC's use
  resembles what it learned from.
- IQ3_XXS was not measured again after these changes.

**Beside upstream's engine.** Upstream's `f1d00956` on the same PC, file and context length generated 29.9 tokens per second
and read the 4K prompts at 540 (repeated text) and 494 (code), with fp16 K/V, from one load of three runs. This is not like for like: upstream does not draft by default when
experts are in RAM, and this engine drafted one token a step. Upstream's engine is made for cards that hold the whole
model, and its own numbers for that case are in [COMPARISON.md](COMPARISON.md#mistral-5-nano).

The branch `pr/ram-experts-cpu` has a change to upstream's engine that computes its RAM experts on the CPU
(`--ram-experts cpu`). There, without drafts, generation went from 32.1 to 50.8 tokens per second after a short prompt and from
29.9 to 46.2 after a 4.5K one. With drafts, in one run each after the short prompt, upstream's engine made 31.1 (two a
step), and 59.4 with the change (one a step). It is not part of this fork's `main`.

### Tried and left out

| Idea | Result |
| --- | --- |
| Moving experts between RAM and GPU while it runs | Generation +6%, 4K code prompts -36%. |
| Copying MXFP4 experts to the GPU for prompts | Repeated text +7%, code -4%, follow-up turns 12% slower. |
| Two drafts a step | Generation +0.7%, within the noise. |

### Measuring your own changes

Compare two builds, or one switch on and off, with nothing else running:

- Load the model twice for each side, in the order A, B, B, A, and take medians. One load says little: the same setting
  varies by a few percent.
- Use temperature 0 and the same texts, and check the drafts accepted: generation follows them.
- Test a 4K prompt of code as well as one of repeated text. Two of the ideas above helped one and hurt the other.
- Keep builds and other programs off the PC. A compile in the background cost runs here more than half their speed.

`lamina bench --config FILE` measures one setup ([SETUP.md](SETUP.md)).

## Known failures

These tests failed before the merge of upstream too, and are open: `sequence_cache_spill_test`,
`conversation_titles_test` (and its restart test) and `nemo_prompt_parity` (its FP8 attention case).
