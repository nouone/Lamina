# Muse Glimmer 1.5 in this fork

This fork runs Muse Glimmer 1.5 30B (GGUF architecture `muse-glimmer`) on glimmer-turbo, a llama.cpp made faster for
this model by [ApatheticMioz](https://github.com/ApatheticMioz/glimmer-turbo-win) (MIT). Turbo is not a part of Lamina:
it is a DLL that `lamina` loads when a config names a Glimmer file. The server, the chat form, the web app, the Monitor
and the saved conversations are Lamina's, as for every model.

## What it needs

- Windows and one NVIDIA GPU with 24 GB (tested on an RTX 3090). The whole model sits on that GPU.
- The engine beside the program: `engines\glimmer-turbo\lamina-glimmer-turbo.dll` with its DLLs, in the folder of
  `lamina.exe`.
- The model file. In the same folder, both found by themselves with `lamina serve -m`: its drafter (`dflash-*.gguf`) and
  its image projector (`mmproj-*.gguf`).

## Building the engine

With what turbo's own build needs (Visual Studio's C++ tools, the CUDA Toolkit, Git):

```
powershell -ExecutionPolicy Bypass -File engines\glimmer-turbo\build.ps1 -Into build
```

It fetches turbo from [this fork's copy](https://github.com/nouone/glimmer-turbo-win) at the version
`engines/glimmer-turbo/TURBO_VERSION` pins, checks and applies turbo's patches, adds `lamina-hooks.patch` (a few lines),
builds the DLL and copies it with its DLLs beside `build\lamina.exe`.

## Running it

```json
{
  "model": "D:/models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
  "model_name": "muse-glimmer-1.5-30b",
  "gpu": ["RTX 3090"],
  "args": {
    "max-context": 262144,
    "conversation-cache-mib": 16384,
    "conversation-spill-mib": 32768,
    "conversation-spill-dir": "D:/cache/glimmer"
  },
  "vision": { "mmproj": "D:/models/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", "gpu": true }
}
```

`lamina serve --config glimmer.json`, or as an item of a list config for the model picker.

With pictures on, 262,144 tokens of context fill about 22.8 of an RTX 3090's 24 GiB. At 524,288 the first large
picture found no VRAM.

| Option | What it does here |
| --- | --- |
| `--max-context N` | The context, in tokens. |
| `--kv q8_0`, `--kv fp16` | The K/V cache's format; `q8_0` by default. |
| `--drafter FILE`, `--no-drafter` | The DFlash2 drafter, else the one beside the model; none. |
| `--drafts-per-step N` | Drafts a step, 15 by default; 0: none. |
| `--lora FILE`, `--lora-scaled FILE:SCALE` | Adapters. A request's `lora` list sets their scales for that request. |
| `--conversation-...` | The saved conversations, in RAM and on disk: [CONVERSATION-CACHE.md](CONVERSATION-CACHE.md). |
| `--engine-args "WORDS"` | Turbo's own options (`llama-server`'s), split at spaces. |
| `--engine-library FILE` | Another DLL than the one beside the program. |

Requests run one at a time. The engine takes no videos and lends no VRAM.

A conversation is saved whole: the model's K/V, turbo's checkpoints and the drafter's state. The date Glimmer is told is
the day the conversation started, so a new day does not make it read a long conversation again.

When turbo meets a GPU error, such as no VRAM left, it cannot go on in that process. Lamina stays up, answers requests
with the reason, and has to be restarted to run a model again.

## The engine socket

`include/lamina/engine_socket.h` is a C interface: load, unload, generate, cancel, the conversation's state as one block
of bytes (its size, get, set, clear) and a picture's places in a prompt. Lamina gives the engine what it needs (its
settings, the GPU, where log lines go), and the engine knows nothing else of Lamina. Another engine is another folder in
`engines/`, a DLL that exports `lamina_engine_entry`, plus the model's chat form in `src/server`.
`tests/socket/fake_engine.cpp` is the smallest one.

## A newer turbo

Lamina's side of turbo is `engines/glimmer-turbo`: `adapter.cpp`, which fills in the socket with turbo's server core, and
`lamina-hooks.patch`, 15 lines in one of its files, which include `lamina-hooks.inc`. To move to a newer version:

1. `build.ps1 -Turbo https://github.com/ApatheticMioz/glimmer-turbo-win -Version v0.7.0 -PrepareOnly` fetches it from the
   original and says whether the patch still goes on.
2. On GitHub, "Sync fork" on this fork's copy, so that it has the new version's commit. Write the version and its
   commit into `TURBO_VERSION`.
3. `build.ps1 -Into build`, then a chat, a picture and a restart.
