# Lamina

> **This fork** (nouone/Lamina) adds a persistent conversation cache, cache-preserving reasoning-effort switching,
> a GGUF audit tool and Qwen4-35B-A3B MTP notes on top of upstream Lamina's `main`: see [FORK.md](FORK.md).

Lamina is an inference engine, meticulously optimized to run on several consumer cards, 5070 Ti + two 3090s in my case. Single card setups benefit from some optimizations as well.

Supported models:
- [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (unsloth)
- [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (unsloth UD-IQ1_M through Q8_0, ISTA-DASLab's GSQ-RCO IQ3_S, Gyro-L)
- [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) (unsloth)
- [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (unsloth)
- [Hy4-flash](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) (AngelSlim)
- [Inkling 2 Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (unsloth)

Speeds against llama.cpp and Strata on one PC are in [docs/COMPARISON.md](docs/COMPARISON.md).

Support for other quants may be added upon request.

## Requirements

- **An NVIDIA GPU**, RTX 30, 40 or 50 series, or the workstation cards of those generations, with a driver for CUDA 13. Qwen3.8-Flash-Next should run on one GPU that nothing else uses (no display, no other program: its host loop spin-waits on it); Qwen3.6 and Qwen3.8-27B run on one that drives the display too. Up to three more GPUs become further expert tiers or a layer split's cards, these may drive the display.
- **RAM** for the experts:

  | Model file | RAM taken |
  | --- | --- |
  | Qwen3.8-Flash-Next, [ISTA-DASLab's GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | ~53 GB |
  | Qwen3.8-Flash-Next, [unsloth's UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | ~81 GB |
  | Qwen3.6-35B-A3B, [unsloth's UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF) | ~22 GB on one GPU, ~2 GB split over GPUs that hold it |
  | Qwen3.8-27B, [unsloth's UD-Q6_K_M](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | ~2 GB |
  | Inkling 2 Mini, [unsloth's UD-IQ4_XS](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | ~1 GB (the model in ~16 GB of VRAM); ~14 GB on a smaller card |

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

For Flash-Next, `--drafter` does not accept other MTP formats.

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
  Qwen3.6 and Qwen3.8-27B.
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
- The models: [Qwen](https://huggingface.co/Qwen)'s, under their licenses, in the quantizations of
  [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) and [unsloth](https://huggingface.co/unsloth).
- The draft layer, [eddoursul/Lamina-Qwen3.8-Flash-Next-MTP](https://huggingface.co/eddoursul/Lamina-Qwen3.8-Flash-Next-MTP):
  Qwen's MTP layer, its dense part trained on this engine's output, under the Qwen license.
