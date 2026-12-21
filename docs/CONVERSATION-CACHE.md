# The persistent conversation cache

Lamina's prompt cache ([USING.md](USING.md#the-prompt-cache)) keeps each conversation's state so the next turn reads
only what is new, and parks the conversations another request replaces in RAM, and on disk with
`--conversation-spill-dir`. This page covers what this build adds on top: conversations that survive a restart, a
stable identity per conversation, titles, and the Monitor's controls to see, rename and delete them.

## What it does

- **Conversations survive a restart.** With `--conversation-spill-dir`, the conversations the RAM park evicts or
  refuses, and the live one at shutdown, are written as snapshots. The next start lists them, and a request that
  continues one reads its state back from disk instead of reading the whole prompt again: a long agent session
  resumes in seconds after the server restarts.
- **Each conversation has an identity.** A client sends its own conversation id, and requests with the same id
  continue the same conversation. Without one, the server derives an id from the conversation's opening.
- **Titles.** At its first request a conversation gets a short title, shown in the Monitor and in the shutdown report.
- **The Monitor shows where each conversation lives:** in VRAM (the active one), in RAM, or on disk, with its title,
  and can rename it or delete it from RAM and disk for good.

The persistent tier runs on the Flash-Next engine path (Qwen3.8-Flash-Next and Qwen4-35B-A3B) and on this fork's Mistral
5 Nano engine. The other engines keep the upstream behaviour: their disk tier holds parked conversations only while the
server runs.

## Turning it on

Name a folder and, optionally, its size:

```
lamina serve -m MODEL.gguf --conversation-spill-dir D:\lamina-cache\qwen4 --conversation-spill-mib 131072
```

or in the config: `"conversation_spill_dir": "...", "conversation_spill_mib": 131072`. The RAM park's size is
`--conversation-cache-mib`, and `--conversation-cache-min-tokens` keeps short conversations out of it
([PARAMETERS.md](PARAMETERS.md#the-prompt-cache)).

**Use one folder per model file.** A folder's snapshots carry a fingerprint of the model's shape, the KV format
(`--kv`), the context (`--max-context`), the rope scaling and the checkpoint layout; a start with any of these changed
drops every snapshot. The model file itself is not part of it: two files of the same shape (two quants of one model,
or an abliterated copy) would accept each other's snapshots and continue from state the other file computed. Mistral 5
Nano's snapshots do carry the model file: another file drops them.

At start the log says what it found:

```
lamina serve: conversation cache: the snapshot tier is on: D:\lamina-cache\qwen4, 12 conversation(s) listed, ...
```

and at a restore `restored N tokens from disk in T ms`.

### Storage modes

`LAMINA_CONVERSATION_CACHE_STORAGE`, set before the server starts:

| Mode | Parked conversations |
| --- | --- |
| `auto` | As the options above say. The default. |
| `ram` | RAM only; a configured spill folder is ignored. |
| `nvme` | Disk only: the RAM park's budget is 0. The live conversation and small staging buffers still use memory. |
| `hybrid` | RAM first, the disk past it. Needs a RAM budget above 0. |

`nvme` and `hybrid` need `--conversation-spill-dir` and a positive `--conversation-spill-mib`. If the folder cannot
be opened, the log says why; `nvme` then parks nothing, `hybrid` still parks in RAM.

## The conversation id

Send `lamina_conversation_id` in the request's JSON body on `/v1/chat/completions`, `/v1/messages` or
`/v1/responses`: a non-empty string of letters, digits, `-`, `_`, `.` or `~`, up to 128 characters. Lamina's own chat
page sends one per chat.

```json
{ "model": "qwen4-35b-a3b", "messages": [...], "lamina_conversation_id": "my-agent-session-42" }
```

The id names the conversation's files on disk and its entry in the Monitor. Requests without one get an id derived
from the conversation's opening, which works for a single client but can merge two conversations that open alike.
Internal requests (a title's generation) read the cache and write nothing to it.

## Titles

Lamina names a conversation at its first request, from its opening and before the reply starts. This needs no disk
folder: with conversations in RAM alone they are titled and can be renamed too, and only deleting one needs the disk
tier. On the Qwen3.6 and Qwen3.8-27B engine the loaded model writes the title in a short side generation of at most
512 cells, which touches neither the conversation cache nor the API. Flash-Next's engine path runs it as a short
request kept out of the cache, and the other engines are asked for it in the same way. When that generation cannot run
(batch slots, a live image context, no room for its state, an unusable answer), the title is a preview of the opening.
A name set by hand always wins, and a failed attempt is not retried.

Titles and names are kept in `conversation-titles.json`, `conversation-titles-manual.json` and the files beside them,
in `LAMINA_CONVERSATION_METADATA_DIR`, by default `%LOCALAPPDATA%\Lamina` on Windows, `$XDG_DATA_HOME/lamina` or
`~/.local/share/lamina` elsewhere.

## Deleting a conversation

The Monitor's cache card deletes a conversation from RAM and disk. The deletion sticks: its id goes on the exclusion
list, `cache-exclusions.txt` in the spill folder, and nothing of it is written again while it is listed, even if a
client keeps sending it. The engine reads the list at each request and at shutdown.

## The HTTP endpoints

The Monitor uses these; a client can too. They take JSON (`Content-Type: application/json`), the server's `api_key`
when it has one, and answer only Lamina's own page or an origin in the config's `trusted_origins`. A conversation is
named by its full id hash (64 lowercase hex characters) or by the short id the Monitor shows (up to 8 characters).

| Call | Does |
| --- | --- |
| `GET /api/prompt-title?hash=ID` | The conversation's stored title. |
| `POST /api/prompt-title` `{"hash": ID, "title": T}` | Stores a title. |
| `POST /api/conversation-name` `{"hash": ID, "name": N}` | Sets the name shown, over any title. |
| `POST /api/cache-delete` `{"hash": ID}` | Deletes the conversation from RAM and disk, and its record. |
| `DELETE /api/prompt-title?hash=ID` | The same. |
| `POST /api/cache-exclusions` `{"add": ID}` or `{"remove": ID}` | Edits the exclusion list; answers the list. |

Errors: 400 for a malformed id, 404 for an unknown short id, 409 for a short id that matches more than one
conversation. `GET /props` describes all of this under `capabilities.conversation_cache`, so a client can check that
the server supports it before using it.

## At shutdown

The engine writes the live conversation to disk and prints a report of what the cache holds, with each conversation's
title, to its log and to the server's console.

## Experimental

`LAMINA_CONVERSATION_CACHE_PROVIDER=enhanced` changes how a parked conversation is taken over by a request that
shares only part of it: it borrows the shared start instead of consuming the parked entry. The default is `native`.
The design notes, with what is still to migrate, are in
[CONVERSATION-CACHE-DESIGN.md](CONVERSATION-CACHE-DESIGN.md).
