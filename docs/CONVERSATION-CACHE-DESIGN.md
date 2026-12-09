# Conversation cache: design notes

How the persistent conversation cache ([CONVERSATION-CACHE.md](CONVERSATION-CACHE.md)) was brought onto v0.5's
prompt cache (the "C01" integration), and what is still to migrate.

Compared custom working tree at a7d7ff71 with v0.5 at d93e756e. The custom
tree has local source and test changes beyond its commit. The integration
branch starts from v0.5.

| Area | Native v0.5 | Custom working tree and migration gap |
| --- | --- | --- |
| Sequence state | SequenceCache ranks actual rendered IDs and image keys, checks the request state tag, and runs engine checkpoint and KV hooks. | Keep these hooks. Add a durable compatibility identity supplied by each engine before any cross-process restore. |
| RAM and NVMe | ConversationCache caps parked RAM and slots. DiskTier streams KV ranges through bounded staging, can hold a disk-only parked entry, and can extend a file still associated with a live sequence. Its files belong to the current process. | ConversationDiskPolicy adds spill admission, storage modes, RAM headroom and restore checks. Preserve range streaming when adding durable storage. Avoid concurrent whole-KV snapshots. |
| Persistence | Process-local disk files and an in-memory parked index. | ConversationSpill has a fingerprinted format, startup index, capacity and idle handling, bounded background writes, and prewarm and shutdown hooks. The present v3 format has no payload checksum. Durable storage and integrity need a separate migration and recovery tests. |
| Identity | Token/image reuse, request tag, heuristic supersession. | Custom headers and spill records carry chat identity, source, revisions and filename metadata, with fork/parent and completeness rules. Extract these as metadata policy before replacing native destructive supersession. |
| Lifecycle and diagnostics | Park eviction and shedding, disk budget/free-space floor, cache clearing and residency summaries. | Custom code adds deletion, exclusions and expiry, plus restore and spill outcome counters. Deletion must coordinate live, parked, queued and committed entries. Tests in the old tree cover cache deletion, spill and fingerprinting. |

## First provider hook

At choose_start, after state-tag comparison, rendered token/image matching and
checkpoint selection, dispatch the parked donor decision to a policy function.
The existing chooser owns ranking and session selection. SequenceCache still
owns checkpoint allocation, donor pinning, restore, and KV/file lifetime. The
static library sees only matched cells and the latest checkpoint, and never
allocates or copies state.

Native remains the default. Set LAMINA_CONVERSATION_CACHE_PROVIDER=enhanced
before starting an integration build to enable the initial policy. Enhanced
borrows partial matches instead of consuming a parked entry based on a
supersession heuristic. A match through the newest checkpoint can still take
the entry. RAM and native disk share this hook. Process-local model ownership,
request tags, rendered tokens and image keys bound reuse in this slice.

## Remaining migration

Move storage/lifecycle policy behind the provider incrementally. Define the
durable identity from model contents and engine state format, KV representation,
layout and adapter configuration. Compare the full identity before selecting a
persistent entry. Test incompatible identities, interruption and corruption,
then migrate indexed persistence, parent and revision handling, exclusions,
deletion and diagnostic counters. Existing custom spill files require a format
decision and validation. HTTP and template work are outside C01.

## Storage modes

Set LAMINA_CONVERSATION_CACHE_STORAGE before launching the integration server.
The storage mode is independent of LAMINA_CONVERSATION_CACHE_PROVIDER.

| Mode | Parked state |
| --- | --- |
| auto | Existing Lamina behavior and cache flags. This is the default. |
| ram | RAM parking. Ignores any configured disk spill tier. |
| nvme | Disk parking. RAM parking budget is zero. Live GPU state and small I/O staging buffers are still used. |
| hybrid | RAM parking with disk overflow. Set a positive RAM cache budget. |

For nvme and hybrid, pass --conversation-spill-dir and a positive
--conversation-spill-mib. If the disk cannot be opened, the engine logs the
reason. NVMe-only then has no parked cache. Hybrid can still park in RAM.
The disk tier is process-local. Mode selection is currently at startup.

## Model-generated titles

After the first successful reply, the native Qwen engine can generate the
Monitor title using its loaded model weights and a temporary sequence of at
most 512 cells per stage. The title operation uses neither a public server
request nor the conversation cache. Its KV, recurrent state and output buffer
are discarded before normal generation resumes.

The title waits for the engine turn. If the engine uses batch slots, has a
live image context, cannot allocate the temporary state, or returns an invalid
title, the Monitor shows an opening preview. Only a usable model title is
written to conversation-titles.json.
Existing titles and manual names keep priority. The metadata format and
LAMINA_CONVERSATION_METADATA_DIR are shared with the preview-title build.
