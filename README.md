# Lamina

One Lamina, with engines you can plug in. An engine made by another project joins as a DLL behind one interface, and
you use it as you use the built-in ones: the same command, chat page, Monitor and saved chats. Such an engine stays its
own project, so its updates come in without rewriting Lamina: [docs/GLIMMER.md](docs/GLIMMER.md).

> This is nouone's fork of [eddoursul/Lamina](https://github.com/eddoursul/Lamina):
> [what it adds](#what-this-fork-adds).
>
> Support this fork:
>
> <a href="https://buymeacoffee.com/nou.one"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy me a coffee" height="36"></a>

Lamina is an inference engine, meticulously optimized to run on several consumer cards, 5070 Ti + two 3090s in my case. Single card setups benefit from some optimizations as well.

![The Monitor page with a conversation cache across VRAM, RAM and disk, and recent requests](docs/images/monitor.png)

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
- **Muse Glimmer 1.5 on glimmer-turbo.** Another project's engine, loaded as a DLL behind a small interface, with
  Lamina's server, pictures, LoRA adapters and saved conversations around it: [docs/GLIMMER.md](docs/GLIMMER.md).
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

- **They survive a restart** on Qwen3.8-Flash-Next, Qwen4-35B-A3B and Mistral 5 Nano, which save them to disk and read
  them back: [docs/CONVERSATION-CACHE.md](docs/CONVERSATION-CACHE.md).
- **Each has an identity**, from the client's own id or its opening, on all three chat APIs.
- **Each gets a title**, written by the loaded model where it can, and a name you set wins over it.
- **You can delete one for good** on the same three, from RAM and disk. Clients can name and delete conversations
  over HTTP.

**The Monitor page**

- **A conversation cache card** shows what VRAM, RAM and disk hold, and lists the chats by name where the model's engine
  reports them. A chat's Rename and Evict buttons show under the pointer; Evict works on Flash-Next, Qwen4 and
  Mistral 5 Nano.
- **Recent requests** show new and reused tokens, mark cache misses, and highlight the chat a request belongs to.
- **A hardware card** has each GPU's memory, load, temperature, power and PCIe link beside the CPU, RAM and disk.
  On Flash-Next, Qwen4 and Mistral 5 Nano it also counts the model's experts on each GPU and those in RAM, which the
  CPU's row shows as "<5%" when only a few wait there for a card.
  The (i) beside the RAM shows what uses it: Lamina's share, split into its experts, tables and chat cache, and the
  rest: other programs, the memory Windows compressed, and Windows and its drivers.
- **A summary on top** shows the model, its quant, context and K/V format, average speeds and how much the cache saved.
- **While a model loads**, the cards blur behind a bar that fills against that model's usual load time, kept from its
  last loads and the previous model's unloads. A model's first load shows a moving bar instead. A failed load says why.

![The Monitor page while a model loads: the cards blur behind a progress bar](docs/images/monitor-loading.png)

**Tools**

- **`tools/gguf_audit.py`** checks a re-uploaded model file against its source:
  [docs/SETUP.md](docs/SETUP.md#checking-a-re-uploaded-model-file).
- **`lamina bench --foreign`** measures another program's OpenAI-compatible server with the same requests:
  [docs/PARAMETERS.md](docs/PARAMETERS.md#the-commands-own-options).
- **Notes on Qwen4-35B-A3B's updated MTP layer**, with measured speeds: [FORK.md](FORK.md).

- **Tuned configs** for an RTX 3090 with an RTX 5070 Ti, for five model files:
  [configs/3090-5070ti](configs/3090-5070ti/README.md).

[FORK.md](FORK.md) has the details and what differs from upstream.

### Why Mistral 5 Nano

It scores above larger models in [Artificial Analysis](https://artificialanalysis.ai/articles/mistral-5-flash-and-nano)'
tests, and this fork runs it on two consumer cards. Their scores as of 2026-12-21, higher is better, the best of each
row in bold:

| Benchmark | Mistral 5 Nano Preview (max), 95B | Inkling 2 Small, 594B | Qwen4 35B A3B (xhigh), 35B | Qwen3.8-Flash-Next, 125B |
| --- | --- | --- | --- | --- |
| **Intelligence Index** | **35.6** | 30.7 | 24.7 | 28.2 |
| AA-Briefcase v1.1 | **54.6** | 51.4 | 49.4 | 53.2 |
| AutomationBench-AA | **70.2** | 45.6 | 57.9 | 55.9 |
| GDP.pdf | 23.6 | **25.2** | 15.6 | 15.6 |
| FrontierCode 2.0-AA | **28.2** | 25.4 | 16.1 | 27.1 |
| Terminal-Bench 4.1 | **32.8** | 13.6 | 21.2 | 24.2 |
| Terminal-Bench-Science 0.1 | **18.1** | 5.7 | 5.2 | 7.1 |
| CritPt v2 Hard | **40.0** | 35.0 | 13.5 | 24.5 |
| AA-Omniscience v1.1, accuracy | 19.7 | **33.8** | 18.9 | 23.5 |
| AA-Omniscience v1.1, non-hallucination | **82.4** | 73.3 | 79.6 | 53.2 |
| HLE-Diamond | 24.6 | **28.7** | 11.1 | 16.3 |

| Benchmark | Mistral 5 Nano Preview, 95B | GLM-5.3-Flash (max), 320B |
| --- | --- | --- |
| **Cyber Index** | **64.4** | 49.9 |
| CWE-Bench-AA | **68.3** | 55.8 |
| DeepsecBench-AA (F2) | **41.6** | 19.9 |
| CyberGym-E2E-AA | **83.2** | 74.0 |

Its speed here, on an RTX 3090 and an RTX 5070 Ti with 262,144 tokens of context and a third of the experts in RAM:

| Engine | Drafts | Generation, tokens per second |
| --- | --- | --- |
| This fork | 1 a step | 123 to 129 |
| Upstream | none, its default here | 30 to 32 |
| Upstream | 2 a step | 31 (one run) |
| Upstream with this fork's `pr/ram-experts-cpu` change | 1 a step | 59 (one run) |

- **The scores are not this file's.** Artificial Analysis tested the official preview. The speeds are from a Heretic
  finetune's MXFP4_MOE file, whose answers may score differently.
- **The speeds are not one test.** The rows come from different sessions, with other prompts and K/V formats. Upstream's
  engine is made for cards that hold the whole model, which these two do not:
  [docs/NEMOCHONK.md](docs/NEMOCHONK.md#measured).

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

## Run the server

`lamina serve` starts a server with a web app and OpenAI, Anthropic and Responses APIs.

### One model

```
lamina serve -m Qwen3.8-27B-UD-Q6_K_XL.gguf
lamina serve -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --drafter Lamina-Qwen3.8-Flash-Next-MTP.gguf
```

The server prints its address when it is ready. Open it in a browser to chat. Only your PC can reach it unless you
[open it to the network](docs/USING.md#from-other-devices).

### Config files

A config file keeps a model's settings, so you don't type them each time. Let Lamina write one, then start with it:

```
lamina write-config qwen4.json -m Qwen4-35B-A3B-UD-Q4_K_XL.gguf <other options>
lamina serve --config qwen4.json
```

It is a text file you can edit: [its keys](docs/SETUP.md#the-config), [every option](docs/PARAMETERS.md).

### Several models

Write a config for each model, then list them in one more file, such as `lamina.config`:

```json
{
  "host": "127.0.0.1",
  "port": 8080,
  "models": [
    {"config": "flash-next.json", "name": "flash-next"},
    {"config": "qwen4.json", "name": "qwen4"}
  ]
}
```

```
lamina serve --config lamina.config
```

Paths start from the folder this file is in. The port is this file's, not the models' own.

### Switching models

One model is loaded at a time, the first in the list at the start. To switch:

- **In the web app**, pick a model in the menu at the top.
- **Over the API**, put its name in the request's `model`:

  ```bash
  curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "qwen4", "messages": [{"role": "user", "content": "Hello!"}]}'
  ```

The loaded model finishes its answers and unloads, then the new one loads. Your request waits for it.
`GET /v1/models` lists the models and shows which one is loaded.

More: [aliases and settings per model](docs/USING.md#several-models), [connecting clients, pictures and MCP tools](docs/USING.md),
[example configs for an RTX 3090 with an RTX 5070 Ti](configs/3090-5070ti/README.md).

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
- [docs/GLIMMER.md](docs/GLIMMER.md): Muse Glimmer 1.5: its engine, options, and how another engine is added.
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
