#pragma once

#include "json.hpp"
#include <functional>
#include <string>
#include <string_view>

namespace lamina {

std::string conversation_hash(const json& request);
/// a file of the server's own beside the conversations' names (%LOCALAPPDATA%\\Lamina, $XDG_DATA_HOME/lamina)
std::string lamina_data_file(const std::string& name);
/// The request's conversation id, always the 8-character canonical form (Lumina's session-id convention): an id
/// that already is exactly 8 valid characters passes through untouched; any other identifier (a longer client id,
/// a Codex thread, the opening-derived fallback) is mapped to a deterministic 8-character form, recorded in
/// conversation-ids.json beside the titles so the same source always maps to the same 8 characters and two sources
/// never share one.  "" when nothing names the conversation.
std::string canonical_conversation_id(std::string_view source);
/// The request's conversation id, set when the client sent none: the hash of the prompt's first substantive user
/// turn (the volatile wrappers and the clients' own housekeeping turns out), so every request of a chat derives the
/// SAME identity however its history grows.  A client's own id (session_id, lamina_conversation_id) or a Codex
/// thread's outranks it and is untouched.  Nothing when no user turn names the prompt.
void ensure_conversation_id(json& request, const json& messages);
/// The day (YYYY-MM-DD, local) the conversation started here, kept in conversation-dates.json: a template that writes
/// the date into its system message gets the same one for the whole conversation, whose cached start a new date would
/// throw away.  `starts`: this request is the conversation's first turn, so its day is today.  Today for "".
std::string conversation_date(const std::string& hash, bool starts);
/// the title path's diagnostics: one line per step, appended to %TEMP%\lamina-title-diag.log (a build aid while the
/// generation's failure is being run down; the server's console lines go to log_line as well)
void title_diag(const std::string& line);
void remember_title_prompt(const json& request, const json& messages);
/// A conversation the engine's cache now holds (its hash from a CACHE line): queued for its title when it has none,
/// was never named, and has no stored state (done or failed).  One attempt per conversation, ever; a failure is
/// recorded in the metadata and never retried, even after a restart.
void remember_cached_conversation(const std::string& hash);
/// The queued conversation's one title attempt: `generate(instruction, opening)` returns the model's title text
/// ("": none).  A conversation that is not queued (never seen, named, generated or failed before) is left alone.
void complete_conversation_title(const std::string& hash,
                                 const std::function<std::string(std::string_view, std::string_view)>& generate);
/// The title to show for a conversation the persistent tier is saving at shutdown: the manually assigned name
/// first, the generated title second, the stored preview last; "" when none of the three exists.  `chat` is the
/// tier entry's 64-hex identity hash, `chat_name` the client's own conversation id (either may be empty).
std::string shutdown_title_for(const std::string& chat, const std::string& chat_name);
json conversation_display_titles(const json& cache);

/// The stored title of one conversation, as /api/prompt-title reads and writes it: `set` null reads ("" when the
/// conversation has no title), `set` pointing at a string writes it - a manual name (conversation-names.txt) wins,
/// then the API-set title, then the generated one, then the stored preview.  An empty write erases the title the
/// server stored itself (a manual name stands); an API-set title is kept ahead of any model-generated one -
/// complete_conversation_title fills only a conversation the API has not named.  Throws on a store that cannot be
/// written, so the endpoint reports the failure instead of claiming a save.
std::string conversation_title(const std::string& hash, const std::string* set = nullptr);
/// The conversation's whole record goes: the title entry, its stored preview, the queued attempt, the failure and
/// echo marks, and the manual name - every key the conversation is known by.  Used by the cache purge.
/// The conversation's whole record goes: the title entry, its stored preview, the queued attempt, the failure and
/// echo marks, and the manual name - every key the conversation is known by.  Used by the cache purge.
void forget_conversation_record(const std::string& hash);
/// The identities this server's stores may hold the conversation's snapshots and titles under beside `hash`:
/// the sha256("client:"+id) pair, found in the ids record when only one form is given.  A deletion covers every
/// form, so a snapshot written under the legacy key does not stand after its conversation is deleted.
std::vector<std::string> legacy_conversation_identities(const std::string& hash);

}   // namespace lamina
