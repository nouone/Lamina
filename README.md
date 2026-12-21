# Lamina

> This is nouone's fork of [eddoursul/Lamina](https://github.com/eddoursul/Lamina):
> [what it adds](#what-this-fork-adds).

Lamina is an inference engine, meticulously optimized to run on several consumer cards, 5070 Ti + two 3090s in my case. Single card setups benefit from some optimizations as well.

Supported models:
- [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (unsloth)
- [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (unsloth UD-IQ1_M through Q8_0, ISTA-DASLab's GSQ-RCO IQ3_S, Gyro-L)
- [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) (unsloth)
- [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (unsloth)
- [Hy4-flash](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) (AngelSlim)
- [Inkling 2 Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (unsloth)
- Gemma 4 QAT [E2B](https://huggingface.co/unsloth/gemma-4-E2B-it-qat-GGUF), [E4B](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF), [12B](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF), [26B-A4B](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF) and [31B](https://huggingface.co/unsloth/gemma-4-31B-it-qat-GGUF) (unsloth, Google) (pending release)
- [Mistral 5 Nano Preview](https://huggingface.co/lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF) (lmstudio-community's MXFP4_MOE, unsloth) (pending release)

Speeds against llama.cpp and Strata on one PC are in [docs/COMPARISON.md](docs/COMPARISON.md).

Support for other quants may be added upon request.

## What this fork adds

Everything upstream had on 2026-12-21, and:

**Models and speed**

- **Mistral 5 Nano (NemoChonk) on GPUs that do not hold it.** The experts used most sit on one or two GPUs and the CPU
  computes the others, with drafts from the model file's MTP block. On an RTX 3090 and an RTX 5070 Ti the MXFP4 file
  generates about 125 tokens per second with 262,144 tokens of context. The engine is Khoa1661-TDK's, with parts of
  Alesha's Strata and this fork's own kernels: [docs/NEMOCHONK.md](docs/NEMOCHONK.md).
- **Learned expert placement for Mistral 5 Nano.** The server counts which experts your chats use and puts those on the
  GPUs at the next start. On the same PC generation went from 123 to 128 tokens per second:
  [docs/NEMOCHONK.md](docs/NEMOCHONK.md#learned-placement).
- **Safer tool calls for Mistral 5 Nano.** A call that was cut off, has invalid arguments or names an unknown tool is
  never run, nor is one the model only quotes in its text.

**Serving**

- **Several models from one server**, one loaded at a time, picked by a request's `model` or in the web app's model
  picker: [docs/USING.md](docs/USING.md#several-models).
- **Loading on the first request for models that read pictures too.** Upstream's `--lazy-load` is for text alone.
- **Changing the thinking level keeps the cached conversation** on Inkling 2 Mini and with the fixed Flash-Next template
  too: [below](#cache-preserving-reasoning-effort-switching).

**Conversations**

- **They survive a restart** on Qwen3.8-Flash-Next and Qwen4-35B-A3B, which save them to disk and read them back:
  [docs/CONVERSATION-CACHE.md](docs/CONVERSATION-CACHE.md). Mistral 5 Nano keeps its conversations in RAM while the
  server runs, and has no disk storage yet.
- **Each has an identity**, from the client's own id or its opening, on all three chat APIs.
- **Each gets a title**, written by the loaded model where it can, and a name you set wins over it.
- **You can delete one for good** on Flash-Next and Qwen4, from RAM and disk. Clients can name and delete conversations
  over HTTP.

**The Monitor page**

- **A conversation cache card** shows what VRAM, RAM and disk hold, and lists the chats by name where the model's engine
  reports them (Mistral 5 Nano's does not yet name the ones in RAM). Rename a chat there, or evict it on Flash-Next and
  Qwen4.
- **Recent requests** show new and reused tokens, mark cache misses, and highlight the chat a request belongs to.
- **A hardware card** has each GPU's memory, load, temperature, power and PCIe link beside the CPU, RAM and disk.
- **A summary on top** shows the model, its quant, context and K/V format, average speeds and how much the cache saved.

**Tools**

- **`tools/gguf_audit.py`** checks a re-uploaded model file against its source:
  [docs/SETUP.md](docs/SETUP.md#checking-a-re-uploaded-model-file).
- **`lamina bench --foreign`** measures another program's OpenAI-compatible server with the same requests:
  [docs/PARAMETERS.md](docs/PARAMETERS.md#the-commands-own-options).
- **Notes on Qwen4-35B-A3B's updated MTP layer**, with measured speeds: [FORK.md](FORK.md).

[FORK.md](FORK.md) has the details and what differs from upstream.

## Requirements

- **An NVIDIA GPU**, RTX 30, 40 or 50 series, or the workstation cards of those generations, with a driver for CUDA 13.
- **RAM** for the experts and prompt cache, see model requirements.
- **An SSD**.
- **A 64-bit x86 CPU with AVX2**. 64-bit Arm support is built but not tested with a GPU. The CPU computes the experts no GPU holds, so its cores and the RAM's bandwidth set much of the speed.
- **Windows 10 / 11 or Linux** - no Apple hardware to test on, sorry.
- **To build:** [docs/SETUP.md](docs/SETUP.md#building).

## Install

Extract the archive of a [release](https://github.com/eddoursul/Lamina/releases) for your platform into a folder.

### MTP

When using Qwen 3.8 Flash Next (any supported quant), download Lamina's optimized draft layer [Lamina-Qwen3.8-Flash-Next-MTP.gguf](https://huggingface.co/eddoursul/Lamina-Qwen3.8-Flash-Next-MTP/blob/main/Lamina-Qwen3.8-Flash-Next-MTP.gguf) (0.8 GB):

```
download-draft-layer.bat MODEL_FOLDER      (Windows)
./download-draft-layer.sh MODEL_FOLDER     (Linux)
```

Load with `--drafter <file>` or the configuration line:
`"--drafter", "<folder>/Lamina-Qwen3.8-Flash-Next-MTP.gguf"`

For Flash-Next, `--drafter` also takes unsloth's [MTP heads](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/MTP) (`mtp-Qwen3.8-Flash-Next-*.gguf`), and the server uses one beside the model when Lamina's layer is not found. Lamina's layer is faster and takes less VRAM.

Mistral 5 Nano drafts with its MTP block: lmstudio-community's MXFP4_MOE holds it; with unsloth's or ggml-org's files, put the repository's `mtp-*.gguf` beside the model (or name it with `--drafter`). (This fork's engine drafts with the model file's own block alone: [docs/NEMOCHONK.md](docs/NEMOCHONK.md).)

### Video pi extension

I have not found a suitable pi extension for native video support, so I made a new one [pi-watch-video](https://github.com/eddoursul/pi-watch-video).

Install it to enable video-capable models to read video files directly.

## Run

```
lamina help
lamina serve -m Qwen3.8-27B-UD-Q6_K_XL.gguf
lamina serve -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --drafter Lamina-Qwen3.8-Flash-Next-MTP.gguf
```

Generate a configuration file:
```
lamina write-config qwen27b.json -m Qwen3.8-27B-UD-Q6_K_XL.gguf <other parameters>
; Run with the created config file
lamina serve --config qwen27b.json
```

How to connect clients, images, image generation, MCP tools and serving on a network:
[docs/USING.md](docs/USING.md); every option: [docs/PARAMETERS.md](docs/PARAMETERS.md).

## A fixed chat template

The server renders prompts with the chat template in the model's file. Lamina also includes
[froggeric's fixed template for Qwen 3.5, 3.6 and 3.8](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates)
(v22.5) in `data/chat-template-froggeric-v22.5.jinja`. Qwen3.8-Flash-Next was observed to hallucinate less on short prompts with this template enabled.

To enable, add this key to the model's config or use `--chat-template-file` on the command line:

```json
"chat_template_file": "data/chat-template-froggeric-v22.5.jinja"
```

## Cache-preserving reasoning-effort switching

`"effort_position": "end"` in the model's config (or `--effort-position end`) places the request's reasoning-effort
instruction right before the answer instead of in the first system turn, so changing the thinking level leaves the
conversation's cached prefix intact: the read resumes at that turn's start and re-prefills only the turn. Both forms
are supported, each in its own way: a Qwen-form template (Flash-Next's, Qwen4's) takes a trailing system turn built
by the server, and Inkling 2's native template writes its own trailing `Thinking effort level` turn and gets a
checkpoint at its start (`--effort-position end` to the engine). The template decides which; `"start"` (the default)
keeps the placement the model file has, for native-template compatibility.

## Documentation

- [docs/SETUP.md](docs/SETUP.md): the build, a model file, the release binaries, the configs, choosing the GPUs,
  Qwen3.6 and Qwen3.8-27B, Inkling 2 Mini, Gemma 4, Mistral 5 Nano.
- [docs/NEMOCHONK.md](docs/NEMOCHONK.md): Mistral 5 Nano on this fork's engine: setup, options, learned placement, speeds.
- [docs/USING.md](docs/USING.md): the server, its API and web app, clients, pictures, image generation, MCP tools.
- [docs/CONVERSATION-CACHE.md](docs/CONVERSATION-CACHE.md): conversations that survive a restart, their ids, titles
  and deletion.
- [docs/PARAMETERS.md](docs/PARAMETERS.md): every option of the server and the engine, its default and what it
  trades.
- [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md): the engine.
- [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md): when something goes wrong.
- [docs/COMPARISON.md](docs/COMPARISON.md): speeds, memory and agreement with llama.cpp, against llama.cpp and
  Strata.
- [examples/](examples/README.md): the configs of the PC Lamina is developed on.
- [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md): reporting problems, pull requests, what the
  server exposes.

*The docs are not pruned from AI fluff yet.*

## License and credits

Lamina is under the MIT license ([LICENSE](LICENSE)), as Strata is. Some parts carry their own: `third_party/ggml`
(MIT, llama.cpp's), the web app's font, [Outfit](https://github.com/Outfitio/Outfit-Fonts) (SIL Open Font License 1.1,
`src/server/web/fonts/OFL.txt`), froggeric's chat template (Apache-2.0, unmodified,
`data/chat-template-froggeric-v22.5.LICENSE`), llama.cpp's Jinja engine (`src/server/vendor`, MIT) and the libraries in
`third_party` (cpp-httplib, nlohmann/json, gguf-py: MIT; stb_image: public domain or MIT; libwebp: BSD-3-Clause). It
builds on:

- [Strata](https://github.com/Niko1221/Strata) by Niko1221 and its contributors: the engine Lamina grew from, with ideas
  Strata took from [Splash](https://github.com/incoai/splash), [ninfer](https://github.com/Neroued/ninfer) and
  [HyperQwen](https://github.com/syv-ai/HyperQwen).
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and [ggml](https://github.com/ggml-org/ggml) (MIT): the CPU and
  CUDA kernels it shares, the prompt path's matrix products, the image encoder's tensor library and the arithmetic it
  follows (llama.cpp's multimodal library), the GGUF tools. The build downloads ggml at a pinned commit.
- This fork's Mistral 5 Nano engine: written by [Khoa1661-TDK](https://github.com/eddoursul/Lamina/pull/57), with the
  dense path of [Alesha's Strata](https://github.com/alesha-pro/Strata) (MIT).
- The models: [Qwen](https://huggingface.co/Qwen)'s, under their licenses, in the quantizations of
  [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) and [unsloth](https://huggingface.co/unsloth).
- The draft layer, [eddoursul/Lamina-Qwen3.8-Flash-Next-MTP](https://huggingface.co/eddoursul/Lamina-Qwen3.8-Flash-Next-MTP):
  Qwen's MTP layer, its dense part trained on this engine's output, under the Qwen license.
