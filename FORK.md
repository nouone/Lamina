# This fork

A fork of [eddoursul/Lamina](https://github.com/eddoursul/Lamina), kept in step with its `main`: the fork's work
started on v0.5 (`d93e756e`), and upstream's `main` was last merged in on 2026-12-21 (`f1d00956`). What Lamina's own docs
say holds here, but for Mistral 5 Nano, which this fork runs on another engine ([NEMOCHONK.md](docs/NEMOCHONK.md)). This
page lists what the fork adds.

| Addition | What it does | Docs |
| --- | --- | --- |
| Thinking level and the cache | `"effort_position": "end"`, which keeps the cached conversation when only the reasoning effort changes, works with Inkling 2's native template too, and the fixed Flash-Next template no longer rewrites the history on a change. | [README](README.md#cache-preserving-reasoning-effort-switching), [PARAMETERS.md](docs/PARAMETERS.md) |
| Conversation cache | Conversations saved to disk that survive a restart (Flash-Next and Qwen4), an id per conversation on all three chat APIs, titles, names, and deletion (Flash-Next and Qwen4), with HTTP endpoints for clients. Mistral 5 Nano keeps conversations in RAM only. | [docs/CONVERSATION-CACHE.md](docs/CONVERSATION-CACHE.md) |
| Monitor | The conversation cache card (each chat by tier, rename, evict), a hardware card for every GPU, a model summary with average speeds and cache reuse, cache misses and new tokens in Recent requests, and the quant read from the model's name. | [docs/USING.md](docs/USING.md#the-web-app) |
| Mistral 5 Nano (NemoChonk) | An engine that keeps the experts used most on one or two GPUs and computes the others on the CPU, with drafts from the file's MTP block. Written by Khoa1661-TDK, with Alesha's dense path. | [docs/NEMOCHONK.md](docs/NEMOCHONK.md) |
| Learned expert placement | The engine counts which experts this PC's chats use and fills the GPUs by it at the next start. Mistral 5 Nano uses it. | [docs/NEMOCHONK.md](docs/NEMOCHONK.md#learned-placement) |
| Several models | One server lists several models and loads one at a time, by a request's `model` or the web app's picker. | [docs/USING.md](docs/USING.md#several-models) |
| Lazy loading | `--lazy-load` works for a model with an image encoder too; upstream's is text only. | [docs/USING.md](docs/USING.md#sharing-the-gpu) |
| Mistral tool calls | A call that is cut off, has invalid arguments, names an unknown tool or is only quoted in text is not run. | |
| Tools | `tools/gguf_audit.py`, which checks a re-uploaded GGUF against its source; `lamina bench --foreign`, for another program's server; a fix to `tools/ab_engine.py`. | [SETUP.md](docs/SETUP.md#checking-a-re-uploaded-model-file), [PARAMETERS.md](docs/PARAMETERS.md#the-commands-own-options) |
| Upstream watch | A daily GitHub workflow that opens an issue when upstream has commits this fork lacks. | |

The effort change stands on v0.5 alone. The merge of upstream's `main` of 2026-12-09 carries the conversation cache onto
upstream's reworked prompt cache (start functions, pinned-aware buffers, a disk tier written ahead); its commit message lists what moved where.

## Qwen4-35B-A3B: the December 7 MTP update

Qwen updated Qwen4-35B-A3B's MTP (draft) layer on 2026-12-07 (Qwen/Qwen4-35B-A3B commit `e45bb952`, "Update MTP
weights (1207)"); the main weights did not change. Lamina drafts Qwen4 with the MTP block inside the model file, so a
file downloaded before that date drafts with the old layer. Two ways to the new one, neither needing a code change:

- **A separate MTP file.** Unsloth publishes the updated layer as `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2,006,805,984
  bytes, SHA-256 `09ee7bbe...7cf6`, unsloth/Qwen4-35B-A3B-GGUF commit `00b08184`). `--drafter` takes it beside any
  quant of the model, which stays as it is:

  ```
  hf download unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --revision 00b08184c5b2e4e98cb4c306ac95f86375950aa4 --local-dir D:\models\qwen4-mtp
  lamina serve -m <model> --drafter D:\models\qwen4-mtp\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf
  ```

- **A model file made after the update.** Unsloth re-uploaded the first shard of its quants with the new block on
  2026-12-07 (checked for UD-Q8_K_XL: commit `d49b0dd6`, "Official Qwen4 MTP update"; the file keeps its size, so
  compare its SHA-256 with the repository's to tell the two apart), and ISTA-DASLab's GSQ-RCO quants carry it (as Q4_K).

### Measured

One PC: RTX 3090 (24 GB) and RTX 5070 Ti (16 GB), Ryzen 9 9950X3D, 192 GB DDR5, Windows 11, driver 610.88, CUDA 13.3,
at commit `783236a1` (the v0.5-based build, before the upstream merge). `lamina bench --long`, 3 runs per setting, the model's own sampling (temperature 1.0): short
answers (about 100 tokens) and an agent session's turns (about 60). Decode in tokens per second; "per step" is the
tokens each verify pass yields.

| Setting | Chat | Agent | Per step |
| --- | --- | --- | --- |
| UD-Q6_K_XL, both GPUs, old MTP block, `--spec 4` | 208.6 | 192.1 | 2.06 |
| UD-Q6_K_XL, both GPUs, new MTP file, `--spec 3` | 226.8 | 199.6 | 2.13 |
| UD-Q6_K_XL, both GPUs, new MTP file, `--spec 4` | 228.8 | 210.7 | 2.43 |
| UD-Q6_K_XL, both GPUs, new MTP file, `--spec 5` | 203.8 | 185.6 | 2.44 |
| GSQ-RCO IQ3_XXS, both GPUs, its own MTP block | 260.5 | 238.8 | 2.28 |
| GSQ-RCO IQ3_XXS, both GPUs, new MTP file | 254.0 | 230.1 | 2.27 |
| GSQ-RCO IQ3_XXS, RTX 3090 alone, its own MTP block | 266.8 | 234.5 | 2.32 |

Prompt reading stayed at 6,400-6,700 tokens/s and the agent session's cache hits at 69.4-69.6% in every setting; no
request failed. The same setting run twice differed by up to about 6%, so read gaps below that as noise.

- The new MTP layer gives 18% more tokens per step on the Q6 file; decode rose 3-10%.
- `--spec 4` (three drafts) is the best window; `--spec 5` was slower on both files.
- ISTA-DASLab's IQ3_XXS (15.5 GB) fits one 24 GB card with room to spare: on the RTX 3090 alone it ran as fast as on
  both cards, about 25% faster than the Q6 file, and left the second GPU free. Its own Q4_K MTP block drafted as well as
  the separate Q8_0 file. ISTA-DASLab reports its task average at 100.2% of BF16; this bench measured speed only.
- In daily use on that PC, IQ3_XXS on the RTX 3090 alone averages about 300 tokens/s decode in the Monitor.

### Settings used

- Quality first: UD-Q6_K_XL with `--drafter mtp-Qwen4-35B-A3B-Q8_0.gguf` and `--spec 4` (the default).
- Speed first: GSQ-RCO IQ3_XXS, its own MTP block, `--spec 4`, one 24 GB GPU (`--gpu "RTX 3090"`).
- Either way, one conversation spill folder per model file ([CONVERSATION-CACHE.md](docs/CONVERSATION-CACHE.md)).

### Re-uploads and abliterated copies

Community re-uploads of these files are common. `tools/gguf_audit.py` compares one with the file it claims to come
from and passes it only when its metadata and chat template are the source's and its tensors differ only where its
author says. SC117's abliterated GSQ-RCO IQ3_XXS passes against ISTA-DASLab's: an identical chat template, and exactly
78 tensors changed, three in each of layers 8-33 (`attn_output`, `ssm_out`, `ffn_down_exps`, `ffn_down_shexp`).
