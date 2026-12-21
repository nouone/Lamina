# Configs for an RTX 3090 and an RTX 5070 Ti

The configs one PC runs every day, for reference: RTX 3090 (24 GB) and RTX 5070 Ti (16 GB), both on 8 PCIe lanes,
Ryzen 9 9950X3D (16 cores, AVX-512), 192 GB of DDR5-5800, Windows 11. They were tuned by use, not by a search over
every option.

| Config | Model | Notes |
| --- | --- | --- |
| `nemochonk-mxfp4.json` | Mistral 5 Nano, a Heretic finetune's MXFP4_MOE | 262,144 tokens of context, one draft a step, conversations in RAM (48 GiB) and on disk (32 GiB). |
| `nemochonk-mxfp4-learned.json` | the same | With [learned expert placement](../../docs/NEMOCHONK.md#learned-placement). |
| `nemochonk-iq3_xxs.json` | Mistral 5 Nano, a Heretic finetune's IQ3_XXS | The smaller file, with the cache's defaults. |
| `flash-next-ud-q4_k_xl.json` | Qwen3.8-Flash-Next, unsloth's UD-Q4_K_XL | The per-layer embeddings in RAM, pictures, conversations on disk (60 GiB). |
| `flash-next-iq3_s.json` | Qwen3.8-Flash-Next, ISTA-DASLab's IQ3_S | 786,432 tokens of context through YaRN, conversations on disk (60 GiB). |
| `qwen4-35b-ud-q4_k_m.json` | Qwen4-35B-A3B, unsloth's UD-Q4_K_M | A separate MTP file for drafts, conversations on disk (60 GiB). |
| `lamina-all.config` | all but the learned one | One server, one model loaded at a time ([several models](../../docs/USING.md#several-models)). |

From the clone's folder:

```
lamina check --config configs/3090-5070ti/nemochonk-mxfp4.json
lamina serve --config configs/3090-5070ti/nemochonk-mxfp4.json
```

`check` says whether the model fits and starts nothing.

## Before you use one

- **Paths.** They expect the models in `Lamina-data`, beside the clone, and start from the clone's folder (`"cwd"`). Change
  them to where your files are.
- **GPUs.** Put your cards' names in `"gpu"`, or in `--main-gpu`; `lamina check` lists them.
- **RAM.** `conversation-cache-mib` is up to 48 GiB here. Lower it on a PC with less than 192 GB.
- **Disk.** Give each model file a conversation folder of its own
  ([CONVERSATION-CACHE.md](../../docs/CONVERSATION-CACHE.md#turning-it-on)).
- **Drafts for IQ3_S.** `"--mtp"` names a folder in an earlier format. A new download is one GGUF file
  ([SETUP.md](../../docs/SETUP.md)).
- **Network.** They answer this PC alone. For other names or addresses, see `allowed_hosts` in
  [PARAMETERS.md](../../docs/PARAMETERS.md).
