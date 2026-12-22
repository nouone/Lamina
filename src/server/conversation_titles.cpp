#include "conversation_titles.hpp"

#include "lamina/program/serve_protocol.hpp"
#include "log.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace lamina {
namespace {
namespace fs = std::filesystem;

struct Metadata {
    fs::file_time_type modified = fs::file_time_type::min();   // min(): read again at the next refresh()
    json values = json::object();
};

const fs::path& metadata_dir() {
    static const fs::path dir = [] {
        if (const char* path = std::getenv("LAMINA_CONVERSATION_METADATA_DIR"); path && *path)
            return fs::path(std::u8string(path, path + std::char_traits<char>::length(path)));
#ifdef _WIN32
        if (const char* path = std::getenv("LOCALAPPDATA"); path && *path) return fs::path(path) / "Lamina";
#else
        if (const char* path = std::getenv("XDG_DATA_HOME"); path && *path) return fs::path(path) / "lamina";
        if (const char* path = std::getenv("HOME"); path && *path) return fs::path(path) / ".local/share/lamina";
#endif
        return fs::path(".");
    }();
    return dir;
}

struct TitleFileLock {
    explicit TitleFileLock(const fs::path& path) {
#ifdef _WIN32
        handle = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                             OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        OVERLAPPED offset{};
        if (handle == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open title lock");
        if (!LockFileEx(handle, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &offset)) {
            CloseHandle(handle);
            throw std::runtime_error("cannot lock title file");
        }
#else
        handle = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (handle < 0) throw std::runtime_error("cannot open title lock");
        if (::flock(handle, LOCK_EX) != 0) {
            ::close(handle);
            throw std::runtime_error("cannot lock title file");
        }
#endif
    }

    ~TitleFileLock() {
#ifdef _WIN32
        CloseHandle(handle);
#else
        ::close(handle);
#endif
    }

    TitleFileLock(const TitleFileLock&) = delete;
    TitleFileLock& operator=(const TitleFileLock&) = delete;

#ifdef _WIN32
    HANDLE handle;
#else
    int handle;
#endif
};

std::mutex title_mutex;
std::unordered_map<std::string, std::string> pending;
std::unordered_set<std::string> failed_titles;
std::unordered_set<std::string> reported_titles;   // a failure said once per conversation (until the server restarts)
Metadata generated, names, parents;
Metadata manual;   // conversation-titles-manual.json: the titles /api/prompt-title sets, ahead of any generated one

/// `file` as `name` holds it now, read again only where its write time says it changed.  Two writes inside one tick
/// of the system's clock (up to 16 ms on Windows) carry the same time: a file written less than a second ago is read
/// again at the next call too, so the second one is not missed.
bool refresh(Metadata& file, const char* name, bool as_json) {
    std::error_code ec;
    const auto path = metadata_dir() / name;
    const auto modified = fs::last_write_time(path, ec);
    if (ec == std::errc::no_such_file_or_directory) {
        file = {};
        return true;
    }
    if (ec) return false;
    if (file.modified == modified) return true;

    std::ifstream input(path, std::ios::binary);
    if (!input) return false;
    json values = json::object();
    if (as_json) {
        values = json::parse(input, nullptr, false);
        if (!values.is_object()) return false;
    } else {
        for (std::string line; std::getline(input, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const auto space = line.find(' ');
            const auto start = line.find_first_not_of(" \t", space);
            if (space != std::string::npos && start != std::string::npos &&
                program::proto::valid_conversation_id(line.substr(0, space)))
                values[line.substr(0, space)] = line.substr(start);
        }
        if (input.bad()) return false;
    }
    const bool settled = fs::file_time_type::clock::now() - modified > std::chrono::seconds(1);
    file = {settled ? modified : fs::file_time_type::min(), std::move(values)};
    return true;
}

std::vector<std::string> cached_hashes(const json& cache) {
    std::vector<std::string> hashes;
    // spill_ids: the persistent tier's on-disk snapshots, each with its own pill on the cache card
    for (const char* tier : {"gpu_ids", "ram_ids", "disk_ids", "spill_ids"}) {
        for (const auto& id : jget(cache, tier)) {
            if (!id.is_string()) continue;
            const auto& hash = id.get_ref<const std::string&>();
            if (program::proto::valid_conversation_id(hash)) hashes.push_back(hash);
        }
    }
    return hashes;
}

/// Volatile wrappers removed from an identity and a preview: a client's injected stamps change between requests of
/// the same chat (a date, a session's reminders), so a hash taken through them would fragment one conversation
/// into many.  Balanced wrappers go whole; an unbalanced open tag (a truncation, or a client's inline stamp)
/// cuts everything from it on.
///
/// <standing_prompt> is the envelope agreed with the client for a standing prompt it delivers as a user turn (a
/// model with no system slot): the wrapper is no part of the conversation either way, and standing_prompt_turn()
/// below reads the heading inside it.  The envelope is inert until a client sends it - Lumina's current change
/// reuses <system-reminder>, already listed here - so the heading rule alone carries the fix.  A fenced standing
/// prompt and the user's request merged into one turn still name the conversation: each content part is stripped
/// on its own, so the wrapper's body goes and the request is what is left.
void strip_volatile(std::string& text) {
    static const std::pair<const char*, const char*> kPaired[] = {
        {"<current_datetime>", "</current_datetime>"}, {"<system_reminder>", "</system_reminder>"},
        {"<system-reminder>", "</system-reminder>"},   {"<environment_limitations>", "</environment_limitations>"},
        {"<standing_prompt>", "</standing_prompt>"},
    };
    for (const auto& open_close : kPaired) {
        for (size_t at = text.find(open_close.first); at != std::string::npos; at = text.find(open_close.first)) {
            const size_t close = text.find(open_close.second, at + std::string_view(open_close.first).size());
            if (close == std::string::npos) break;   // unbalanced: not a wrapper here (the cut below takes it)
            text.erase(at, close + std::string_view(open_close.second).size() - at);
        }
    }
    for (const char* tag : {"<current_datetime>", "<system_reminder>", "<system-reminder>", "<environment_limitations>",
                            "<standing_prompt>"}) {
        const size_t at = text.find(tag);
        if (at != std::string::npos) text.resize(at);
    }
}

/// Whether a turn is a client's housekeeping call rather than part of a conversation: title and summary generators,
/// a compaction's hand-off.  They arrive as user turns and every session's title request names it the SAME way.
bool background_utility_turn(const std::string& text) {
    static const char* kLead[] = {
        "Based on the chat history, give this conversation a name",
        "Summarize the conversation so far",
        "Summary of the earlier conversation, provided as background",
        "Summary of the earlier conversation:",
        "Earlier messages of this conversation are not included",
        // the server's own title attempt (service_run's complete_conversation_title): internal, and never a
        // conversation in its own right - its fence is stripped by strip_volatile, but a client that sends the
        // instruction bare must not be queued for a title of its own either
        "Here's the conversation:",
    };
    for (const char* lead : kLead)
        if (text.starts_with(lead)) return true;
    return false;
}

/// A client's standing prompt arriving as a user turn: a model with no system slot gets the instructions as a
/// message, and the first such message is otherwise read as the conversation's opening - which titled chats after
/// the instructions and hashed them into the conversation's identity.  Recognized by its heading-shaped lead, the
/// one form every client's standing prompt opens with ("# System Instructions").  The fence is no part of the rule:
/// strip_volatile() has already taken a balanced envelope whole (body and all) before this runs, so a fenced turn
/// reaches here as its heading or as nothing, and a client that sends the prompt bare is caught by the lead.  Either
/// signal alone is therefore safe, whichever way the coordinated fence lands.  A heading of another kind ("# Notes
/// on the raid battery") is the user's own words and names the prompt as usual.
bool standing_prompt_turn(std::string_view text) {
    if (text.empty() || text.front() != '#') return false;
    text.remove_prefix(std::min(text.find_first_not_of("#"), text.size()));   // any heading level
    const size_t body = text.find_first_not_of(" \t");
    if (body == std::string_view::npos) return false;
    text = text.substr(body);
    const size_t end = text.find_first_of("\r\n");
    std::string heading(text.substr(0, end == std::string_view::npos ? text.size() : end));
    std::transform(heading.begin(), heading.end(), heading.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    // "System Instructions" and "System Instruction" (the observed lead, at any heading level), and the other
    // name a client's standing prompt goes by.  Not a bare prefix on "system prompt": "# System prompt
    // engineering questions" is a user's own heading, and it names the conversation
    return heading.starts_with("system instruction") || heading == "system prompt" || heading == "system prompts";
}

/// The substantive first user turn: the volatile wrappers removed, a text part that is an injected standing prompt
/// dropped, the parts joined by one newline, a housekeeping turn skipped for the user's own words.  A client's
/// sequencer merges the fenced instructions and the request into ONE turn, so the rule reads each part on its own:
/// the standing prompt goes and the user's own words of the same turn are what names the conversation.  Empty when
/// nothing the user wrote names the prompt.
std::string opening_text(const json& messages) {
    for (const json& message : messages) {
        if (jstr(message, "role") != "user") continue;
        const json& content = jget(message, "content");
        std::string opening;
        auto append = [&](const json& text) {
            if (!text.is_string()) return;
            std::string part(strip(text.get_ref<const std::string&>()));   // strip answers with a view: copy it
            if (part.empty()) return;
            strip_volatile(part);
            part = std::string(strip(part));
            if (part.empty()) return;
            if (standing_prompt_turn(part)) return;   // the client's standing prompt: no part of the conversation
            if (!opening.empty()) opening += '\n';
            opening += part;
        };
        if (content.is_string()) append(content);
        else if (content.is_array())
            for (const json& part : content)
                if (jstr(part, "type") == "text") append(jget(part, "text"));
        if (opening.empty()) continue;
        if (background_utility_turn(opening)) continue;
        return opening;
    }
    return {};
}

std::string opening_preview(const json& messages) {
    const std::string opening = opening_text(messages);
    if (opening.empty()) return {};
    return opening.substr(0, std::min(opening.size(), size_t{2048}));
}

std::string title_from_preview(const std::string& preview) {
    std::istringstream words(preview);
    std::vector<std::string> parts;
    for (std::string word; parts.size() < 8 && words >> word;) {
        const bool end = word.back() == '.' || word.back() == '?' || word.back() == '!';
        if (parts.size() >= 2 && end) word.pop_back();
        if (!word.empty()) parts.push_back(std::move(word));
        if (parts.size() >= 3 && end) break;
    }
    if (parts.size() < 3) return preview;
    std::string lower = preview;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (lower.starts_with("tell me ") || lower.starts_with("write ") || lower.starts_with("make up ")) {
        const bool fiction = lower.find("sci-fi") != std::string::npos || lower.find("scifi") != std::string::npos ||
                             lower.find("scify") != std::string::npos ||
                             lower.find("science fiction") != std::string::npos;
        if (fiction && lower.find("story") != std::string::npos) return "Sci-Fi Story Request";
    }
    std::string title;
    for (const auto& word : parts) {
        if (!title.empty()) title += ' ';
        title += word;
    }
    return title;
}

std::string comparable_title(std::string_view text) {
    std::string normalized;
    for (const unsigned char ch : text) {
        if (ch >= 128 || std::isalnum(ch)) normalized += static_cast<char>(std::tolower(ch));
    }
    return normalized;
}

bool echoes_opening(std::string_view title, std::string_view opening) {
    const auto normalized = comparable_title(title);
    return !normalized.empty() && normalized == comparable_title(opening);
}

bool needs_model_title(const json& record, const std::string& opening) {
    const std::string title = jstr(record, "title");
    return title.empty() || (jstr(record, "source") != "model" &&
                             (echoes_opening(title, opening) || title == title_from_preview(opening.substr(0, 120))));
}

/// The hash a manual name or a generated title is stored under: the conversation's own id, or the hash of its
/// client identity (what the server's other stores key under: sha256("client:" + id)).
std::vector<std::string> key_set(const std::string& hash) { return {hash, sha256_hex("client:" + hash)}; }
}   // namespace

std::string lamina_data_file(const std::string& name) { return (metadata_dir() / name).string(); }

void title_diag(const std::string& line) {
    static std::mutex mu;
    const std::lock_guard<std::mutex> lock(mu);
    std::ofstream out(metadata_dir() / "title-diag.log", std::ios::binary | std::ios::app);
    if (!out) return;
    std::time_t now = std::time(nullptr);
    char stamp[32];
    std::strftime(stamp, sizeof stamp, "%m-%d %H:%M:%S ", std::gmtime(&now));
    out << stamp << line << '\n';
}

std::mutex id_mutex;
Metadata ids_meta;   // conversation-ids.json: the 8-character ids this server has issued, by their source's hash

/// The 8-character canonical form of an identifier's source ("client:<id>", "codex:<thread>", "opening:<text>"):
/// the first 8 of its SHA-256, and where another source already holds those 8, the first 8 of that hash's own
/// SHA-256 with a counter - recorded either way, so one source keeps one id across restarts and two sources never
/// share an id (a 32-bit id space needs the ledger; ~1% of 10k conversations would otherwise collide).  An id that
/// already is exactly 8 valid characters IS its own canonical form and never reaches here.  The caller holds
/// id_mutex; the file is written atomically beside the titles.
std::string id8(std::string_view source) {
    refresh(ids_meta, "conversation-ids.json", true);
    const std::string h = sha256_hex(source);
    const auto held_by_other = [&](const std::string& cand) {
        const auto it = ids_meta.values.find(cand);
        return it != ids_meta.values.end() && it.value().get_ref<const std::string&>() != h;
    };
    std::string cand = h.substr(0, 8);
    for (int variant = 1; held_by_other(cand); ++variant)
        cand = sha256_hex(h + "#" + std::to_string(variant + 1)).substr(0, 8);
    if (!ids_meta.values.contains(cand)) {
        ids_meta.values[cand] = h;
        const auto path = metadata_dir() / "conversation-ids.json";
        std::error_code ec;
        fs::create_directories(metadata_dir(), ec);
        const auto temp = metadata_dir() / "conversation-ids.tmp";
        std::ofstream output(temp, std::ios::binary | std::ios::trunc);
        output << py_dumps(ids_meta.values, false, false, 2) << '\n';
        output.close();
        if (output) {
            fs::rename(temp, path, ec);
            ids_meta.modified = fs::file_time_type::min();
        }
    }
    return cand;
}

std::string canonical_conversation_id(std::string_view source) {
    const std::lock_guard<std::mutex> lock(id_mutex);
    return id8(source);
}

std::string conversation_hash(const json& request) {
    for (const char* key : {"session_id", "lamina_conversation_id"}) {
        const std::string client = jstr(request, key);
        if (!program::proto::valid_conversation_id(client)) continue;
        if (client.size() == 8) return client;   // Lumina's convention: its own 8-character id, untouched
        const std::lock_guard<std::mutex> lock(id_mutex);
        return id8("client:" + client);
    }
    const auto& metadata = jget(jget(request, "client_metadata"), "x-codex-turn-metadata");
    json turn;
    if (metadata.is_string() && py_loads(metadata.get_ref<const std::string&>(), turn)) {
        const std::string thread = jstr(turn, "thread_id");
        if (!thread.empty()) {
            const std::lock_guard<std::mutex> lock(id_mutex);
            return id8("codex:" + thread);
        }
    }
    return {};
}

void ensure_conversation_id(json& request, const json& messages) {
    if (!conversation_hash(request).empty()) return;   // the client's own id or a Codex thread's: untouched
    // a client that sends no identifier still gets ONE stable conversation: the 8-character form of the prompt's
    // first substantive user turn, which the later turns only append to - the same chat keeps one identity however
    // its history grows, so its snapshots group under one cache entry (and one title)
    const std::string opening = opening_text(messages);
    if (opening.empty()) return;   // nothing names the prompt (all boilerplate): the request goes unnamed
    const std::lock_guard<std::mutex> lock(id_mutex);
    request["session_id"] = id8("opening:" + opening);
}

std::string conversation_date(const std::string& hash, bool starts) {
    constexpr size_t kKeep = 4096;   // the conversations whose day is kept, the newest
    static Metadata dates;           // conversation-dates.json: hash -> YYYY-MM-DD
    const std::time_t now = std::time(nullptr);
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    char today[16];
    std::strftime(today, sizeof today, "%Y-%m-%d", &local);
    if (hash.empty()) return today;
    const std::lock_guard<std::mutex> lock(id_mutex);
    refresh(dates, "conversation-dates.json", true);
    if (const std::string held = jstr(dates.values, hash); held == today || (!held.empty() && !starts)) return held;
    dates.values[hash] = today;
    while (dates.values.size() > kKeep) {
        auto oldest = dates.values.begin();
        for (auto it = dates.values.begin(); it != dates.values.end(); ++it)
            if (it.value() < oldest.value()) oldest = it;
        dates.values.erase(oldest);
    }
    std::error_code ec;
    fs::create_directories(metadata_dir(), ec);
    const auto temp = metadata_dir() / "conversation-dates.tmp";
    std::ofstream output(temp, std::ios::binary | std::ios::trunc);
    output << py_dumps(dates.values, false, false, 2) << '\n';
    output.close();
    if (output) {
        fs::rename(temp, metadata_dir() / "conversation-dates.json", ec);
        dates.modified = fs::file_time_type::min();
    }
    return today;
}

void remember_title_prompt(const json& request, const json& messages) {
    const std::string hash = conversation_hash(request);
    if (hash.empty()) return;
    std::lock_guard<std::mutex> lock(title_mutex);
    refresh(generated, "conversation-titles.json", true);
    refresh(names, "conversation-names.txt", false);
    if (pending.contains(hash) || pending.size() >= 256) return;
    // a manual name, a stored title or a stored state (done or failed) ends the conversation's naming for good
    for (const std::string& key : key_set(hash)) {
        if (!jstr(names.values, key).empty()) return;
        if (jget(generated.values, key).contains("title_state")) return;
    }
    const std::string preview = opening_preview(messages);
    if (preview.empty()) return;   // a housekeeping turn (a title request, a summary) is no conversation to title
    if (background_utility_turn(preview)) return;   // and never one the metadata queues either
    if (!needs_model_title(jget(generated.values, hash), preview)) return;
    if (!needs_model_title(jget(generated.values, sha256_hex("client:" + hash)), preview)) return;
    if (!preview.empty()) pending.emplace(hash, preview);
}

void remember_cached_conversation(const std::string& hash) {
    if (hash.empty() || !program::proto::valid_conversation_id(hash)) return;
    std::lock_guard<std::mutex> lock(title_mutex);
    // an id that is a background utility turn is no conversation: the title's own GEN (and a summary's) must not
    // queue a title of their own - the loop that minted the 2026-12-05 anonymous pills fed one back as a
    // conversation.  The check reads the queue's own preview and the metadata's, so it holds for ids that arrive
    // from the cache line as well as from a request.
    {
        const auto known = pending.find(hash);
        if (known != pending.end() && background_utility_turn(known->second)) return;
        refresh(generated, "conversation-titles.json", true);
        for (const auto& key : key_set(hash))
            if (background_utility_turn(jstr(jget(generated.values, key), "preview"))) return;
    }
    refresh(generated, "conversation-titles.json", true);
    refresh(names, "conversation-names.txt", false);
    if (pending.contains(hash) || pending.size() >= 256) return;
    for (const std::string& key : key_set(hash)) {
        if (!jstr(names.values, key).empty()) return;                      // a manual name: nothing to generate
        if (jget(generated.values, key).contains("title_state")) return;   // generated or failed before
        if (jget(generated.values, key).contains("preview")) return;       // an older build's failed attempt
    }
    // the opening: this process's copy of the conversation's first user turn, else the metadata's preview
    auto it = pending.find(hash);
    std::string preview = it != pending.end() ? it->second : std::string();
    if (preview.empty()) {
        for (const std::string& key : key_set(hash)) {
            preview = jstr(jget(generated.values, key), "preview");
            if (!preview.empty()) break;
        }
    }
    if (preview.empty()) return;   // no opening known: nothing to title from, and nothing to try later
    // queued for its one attempt before a reply (complete_conversation_title): the attempt itself, and the state
    // it leaves behind (done or failed), happen there - a queueing alone records nothing, so a server that ends
    // before the attempt leaves no false "failed" behind
    pending.emplace(hash, std::move(preview));
}

namespace {

constexpr std::string_view title_instruction =
    "Based on the chat history, give this conversation a name. "
    "Use the first user message to identify the main topic or goal. "
    "Write the title in the same language as that message. Keep it to 3\u20138 words. "
    "Return only the title, without quotation marks, labels, or explanation.";

std::string validated_title(std::string title) {
    const auto start = title.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return {};
    title = title.substr(start, title.find_last_not_of(" \t\r\n") - start + 1);
    if (title.find_first_of("\r\n\"<>") != std::string::npos) return {};
    std::istringstream words(title);
    int count = 0;
    for (std::string word; words >> word;) ++count;
    return count >= 3 && count <= 8 ? title : std::string();
}

void persist_title(const std::string& hash, const std::string& title, const std::string& opening) {
    const auto& dir = metadata_dir();
    fs::create_directories(dir);
    TitleFileLock file_lock(dir / "conversation-titles.lock");
    if (!refresh(generated, "conversation-titles.json", true))
        throw std::runtime_error("cannot read existing conversation titles");
    if (!needs_model_title(jget(generated.values, hash), opening)) return;
    json updated = generated.values;
    auto& entry = updated[hash];
    if (!entry.is_object()) entry = json::object();
    entry["title"] = title;
    entry["source"] = "model";
    entry["title_state"] = "done";
    const auto temp = dir / "conversation-titles.tmp";
    std::ofstream output(temp, std::ios::binary | std::ios::trunc);
    output << py_dumps(updated, false, false, 2) << '\n';
    output.close();
    if (!output) throw std::runtime_error("cannot write conversation titles");
    fs::rename(temp, dir / "conversation-titles.json");
    generated.values = std::move(updated);
}

void persist_failure(const std::string& hash, const std::string& opening) {
    const auto& dir = metadata_dir();
    fs::create_directories(dir);
    TitleFileLock file_lock(dir / "conversation-titles.lock");
    if (!refresh(generated, "conversation-titles.json", true))
        throw std::runtime_error("cannot read existing conversation titles");
    json updated = generated.values;
    auto& entry = updated[hash];
    if (!entry.is_object()) entry = json::object();
    if (!jstr(entry, "preview").empty()) return;   // already recorded: said once
    entry["preview"] = opening.substr(0, 120);
    entry["title_state"] = "failed";
    const auto temp = dir / "conversation-titles.tmp";
    std::ofstream output(temp, std::ios::binary | std::ios::trunc);
    output << py_dumps(updated, false, false, 2) << '\n';
    output.close();
    if (!output) throw std::runtime_error("cannot write conversation titles");
    fs::rename(temp, dir / "conversation-titles.json");
    generated.values = std::move(updated);
}

std::unordered_set<std::string> in_progress;
}   // namespace

void complete_conversation_title(const std::string& hash,
                                 const std::function<std::string(std::string_view, std::string_view)>& generate) {
    if (hash.empty() || !program::proto::valid_conversation_id(hash)) return;
    std::unique_lock lock(title_mutex);
    const auto it = pending.find(hash);
    if (it == pending.end() || !in_progress.insert(hash).second) return;
    // a manual name or an API-set title given after the queueing wins over the attempt: the conversation is
    // named, nothing to generate
    refresh(names, "conversation-names.txt", false);
    refresh(manual, "conversation-titles-manual.json", true);
    for (const std::string& key : key_set(hash))
        if (!jstr(names.values, key).empty() || !jstr(manual.values, key).empty()) {
            pending.erase(it);
            return;
        }
    const std::string opening = it->second;
    lock.unlock();
    title_diag("attempt: hash=" + hash + " opening=" + opening.substr(0, 80));
    std::string title;
    try {
        const std::string raw = generate(title_instruction, opening);
        title_diag("generated: raw=" + raw.substr(0, 200));
        title = validated_title(raw);
        title_diag("validated: " + title);
    } catch (const std::exception& e) {
        title_diag(std::string("exception: ") + e.what());
        log_line(std::string("conversation title generation: ") + e.what());
    }
    if (!title.empty() && echoes_opening(title, opening)) {
        log_line("conversation titles: model echoed the opening request; using the fallback");
        title.clear();
    }
    lock.lock();
    if (title.empty()) {
        failed_titles.insert(hash);
        pending.erase(hash);   // the attempt is spent: however often it is queued or completed after, never again
        in_progress.erase(hash);
        try {
            persist_failure(hash, opening);   // the state outlives the server: no automatic retry after a restart
        } catch (const std::exception& e) {
            log_line(std::string("conversation titles: the failure could not be recorded: ") + e.what());
        }
        if (reported_titles.insert(hash).second)
            log_line("conversation titles: no usable model title for " + hash.substr(0, 8) + "; showing a preview");
        return;
    }
    try {
        persist_title(hash, title, opening);
        pending.erase(hash);
        failed_titles.erase(hash);
        log_line("conversation titles: saved model title for " + hash.substr(0, 8));
    } catch (const std::exception& e) {
        log_line(std::string("conversation titles: ") + e.what());
    }
    in_progress.erase(hash);
}

std::string shutdown_title_for(const std::string& chat, const std::string& chat_name) {
    std::lock_guard<std::mutex> lock(title_mutex);
    refresh(generated, "conversation-titles.json", true);
    refresh(names, "conversation-names.txt", false);
    refresh(manual, "conversation-titles-manual.json", true);
    // the conversation's keys: the client's own id and the tier entry's identity hash, each under its client form
    std::vector<std::string> keys;
    auto add = [&](const std::string& s) {
        if (s.empty()) return;
        keys.push_back(s);
        keys.push_back("client:" + s);
        keys.push_back(sha256_hex("client:" + s));
    };
    add(chat_name);
    add(chat);
    std::vector<std::string> uniq;
    for (const std::string& k : keys)
        if (std::find(uniq.begin(), uniq.end(), k) == uniq.end()) uniq.push_back(k);
    // a manual name first, the generated title second, the stored preview last
    for (const std::string& k : uniq) {
        const std::string t = jstr(names.values, k);
        if (!t.empty()) return t;
    }
    for (const std::string& k : uniq) {
        const std::string t = jstr(manual.values, k);
        if (!t.empty()) return t;
    }
    for (const std::string& k : uniq) {
        const std::string t = jstr(jget(generated.values, k), "title");
        if (!t.empty()) return t;
    }
    for (const std::string& k : uniq) {
        const std::string p = jstr(jget(generated.values, k), "preview");
        if (!p.empty()) return p;
        if (const auto it = pending.find(k); it != pending.end() && !it->second.empty()) return it->second;
    }
    return {};
}

json conversation_display_titles(const json& cache) {
    const auto hashes = cached_hashes(cache);
    json result = json::object();
    if (hashes.empty()) return result;
    std::lock_guard<std::mutex> lock(title_mutex);
    refresh(generated, "conversation-titles.json", true);
    refresh(names, "conversation-names.txt", false);
    refresh(parents, "conversation-parents.txt", false);
    refresh(manual, "conversation-titles-manual.json", true);
    for (const auto& hash : hashes) {
        const std::string legacy = sha256_hex("client:" + hash);
        const std::string parent = jstr(parents.values, hash, jstr(parents.values, legacy));
        std::string title = jstr(names.values, hash);
        if (title.empty()) title = jstr(names.values, legacy);
        if (title.empty() && !parent.empty()) title = jstr(names.values, parent);
        // the API-set name (/api/conversation-name's manual store) stands ahead of a generated title, as
        // conversation_title reads it - without this the card kept showing the generated title after a rename
        if (title.empty()) title = jstr(manual.values, hash);
        if (title.empty()) title = jstr(manual.values, legacy);
        if (title.empty() && !parent.empty()) title = jstr(manual.values, parent);
        if (title.empty()) title = jstr(jget(generated.values, hash), "title");
        if (title.empty()) title = jstr(jget(generated.values, legacy), "title");
        if (title.empty() && !parent.empty()) title = jstr(jget(generated.values, parent), "title");
        if (title.empty() && failed_titles.contains(hash)) {
            const auto preview = pending.find(hash);
            if (preview != pending.end()) title = title_from_preview(preview->second.substr(0, 120));
        }
        if (title.empty())   // a stored failure's preview stands in for the title, across restarts too
            for (const std::string& key : {hash, sha256_hex("client:" + hash)}) {
                title = title_from_preview(jstr(jget(generated.values, key), "preview").substr(0, 120));
                if (!title.empty()) break;
            }
        if (!title.empty()) result[hash] = std::move(title);
    }
    return result;
}

std::string conversation_title(const std::string& hash, const std::string* set) {
    if (hash.empty() || !program::proto::valid_conversation_id(hash)) return {};
    std::lock_guard<std::mutex> lock(title_mutex);
    refresh(generated, "conversation-titles.json", true);
    refresh(names, "conversation-names.txt", false);
    refresh(manual, "conversation-titles-manual.json", true);
    if (set != nullptr) {
        // a write: an empty title erases what the server stored itself (a manual name stands); a non-empty one is
        // kept under every key the conversation is known by, ahead of any model-generated title
        const auto& dir = metadata_dir();
        fs::create_directories(dir);
        TitleFileLock file_lock(dir / "conversation-titles-manual.lock");
        if (!refresh(manual, "conversation-titles-manual.json", true))
            throw std::runtime_error("cannot read the stored conversation titles");
        json updated = manual.values;
        for (const std::string& key : key_set(hash)) {
            if (set->empty()) updated.erase(key);
            else updated[key] = *set;
        }
        const auto temp = dir / "conversation-titles-manual.tmp";
        std::ofstream output(temp, std::ios::binary | std::ios::trunc);
        output << py_dumps(updated, false, false, 2) << '\n';
        output.close();
        if (!output) throw std::runtime_error("cannot write the stored conversation titles");
        fs::rename(temp, dir / "conversation-titles-manual.json");
        manual.values = std::move(updated);
        refresh(manual, "conversation-titles-manual.json", true);   // the rename's timestamp: no re-read loop
    }
    // a manual name first, the API-set title second, the generated one third, the stored preview last
    for (const std::string& key : key_set(hash)) {
        const std::string t = jstr(names.values, key);
        if (!t.empty()) return t;
    }
    for (const std::string& key : key_set(hash)) {
        const std::string t = jstr(manual.values, key);
        if (!t.empty()) return t;
    }
    for (const std::string& key : key_set(hash)) {
        const std::string t = jstr(jget(generated.values, key), "title");
        if (!t.empty()) return t;
    }
    for (const std::string& key : key_set(hash)) {
        const std::string p = jstr(jget(generated.values, key), "preview");
        if (!p.empty()) return title_from_preview(p);
    }
    return {};
}

std::vector<std::string> legacy_conversation_identities(const std::string& hash) {
    std::vector<std::string> out;
    if (hash.empty() || !program::proto::valid_conversation_id(hash)) return out;
    std::lock_guard<std::mutex> lock(id_mutex);
    refresh(ids_meta, "conversation-ids.json", true);
    // the record maps every issued 8-character id to its source's full hash: the id's source is the
    // conversation's other form, and the tier's snapshots and the title stores key under both
    for (const auto& it : ids_meta.values.items()) {
        if (!it.value().is_string()) continue;
        const std::string& full = it.value().get_ref<const std::string&>();
        if (full != hash && it.key() != hash) continue;
        if (!it.key().empty() && it.key() != hash && std::find(out.begin(), out.end(), it.key()) == out.end())
            out.push_back(it.key());
        if (!full.empty() && full != hash && std::find(out.begin(), out.end(), full) == out.end()) out.push_back(full);
    }
    return out;
}

void forget_conversation_record(const std::string& hash) {
    if (hash.empty()) return;
    std::lock_guard<std::mutex> lock(title_mutex);
    const std::vector<std::string> keys = key_set(hash);
    auto erase_from = [&keys](Metadata& file, const char* name, bool as_json) {
        // what the file holds now: a deletion just before this one, or another process, may have rewritten it
        if (!refresh(file, name, as_json) || !file.values.is_object()) return;
        bool changed = false;
        for (const std::string& key : keys)
            if (file.values.erase(key) > 0) changed = true;
        if (!changed) return;
        const auto& dir = metadata_dir();
        std::error_code ec;
        fs::create_directories(dir);
        const auto temp = dir / (std::string(name) + ".tmp");
        std::ofstream output(temp, std::ios::binary | std::ios::trunc);
        if (as_json) output << py_dumps(file.values, false, false, 2) << '\n';
        else
            for (auto it = file.values.begin(); it != file.values.end(); ++it)
                output << it.key() << ' ' << it.value().get<std::string>() << '\n';
        output.close();
        if (output) fs::rename(temp, dir / name);
        file.modified = fs::file_time_type::min();
    };
    pending.erase(hash);
    failed_titles.erase(hash);
    reported_titles.erase(hash);
    in_progress.erase(hash);
    try {
        erase_from(generated, "conversation-titles.json", true);
        erase_from(manual, "conversation-titles-manual.json", true);
        refresh(names, "conversation-names.txt", false);
        bool named = false;
        json kept = json::object();
        for (auto it = names.values.begin(); it != names.values.end(); ++it) {
            bool hit = false;
            for (const std::string& key : keys)
                if (it.key() == key) hit = true;
            if (hit) named = true;
            else kept[it.key()] = it.value();
        }
        if (named) {
            names.values = std::move(kept);
            const auto& dir = metadata_dir();
            const auto temp = dir / "conversation-names.txt.tmp";
            std::ofstream output(temp, std::ios::binary | std::ios::trunc);
            for (auto it = names.values.begin(); it != names.values.end(); ++it)
                output << it.key() << ' ' << it.value().get<std::string>() << '\n';
            output.close();
            if (output) fs::rename(temp, dir / "conversation-names.txt");
        }
    } catch (...) {
        // the cache itself is already gone; a store that cannot be rewritten is reported by the caller
        throw;
    }
}

}   // namespace lamina
