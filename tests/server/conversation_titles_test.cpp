// tests/server/conversation_titles_test.cpp - the conversation titles' state machine: one attempt per conversation
// (queued when its hash first enters the cache, however many times that is said), a manual name wins over any
// attempt, a failure is stored and never retried, and the stored state outlives the server - the "restart" run of
// this test is a second process over the first one's metadata folder (CPU only).
#include "check.hpp"

#include "conversation_titles.hpp"
#include "json.hpp"
#include "lamina/program/serve_protocol.hpp"
#include "sha256.hpp"

#include <filesystem>
#include <fstream>
#include <string>

using namespace lamina;

namespace fs = std::filesystem;

namespace {

json request_with(const std::string& id) { return json{{"session_id", id}}; }

json messages_with(const std::string& opening) { return json::array({json{{"role", "user"}, {"content", opening}}}); }

int generate_calls = 0;
std::string generate_return;
std::string seen_instruction, seen_opening, seen_reply;   // what the generator was handed

std::string counted(std::string_view, std::string_view, std::string_view) {
    ++generate_calls;
    return generate_return;
}

std::string captured(std::string_view instruction, std::string_view opening, std::string_view reply) {
    seen_instruction = std::string(instruction);
    seen_opening = std::string(opening);
    seen_reply = std::string(reply);
    ++generate_calls;
    return generate_return;
}

json cache_with(const std::vector<std::string>& gpu) {
    json c = json::object();
    c["gpu_ids"] = gpu;
    return c;
}

json read_titles(const fs::path& dir) {
    std::ifstream in(dir / "conversation-titles.json", std::ios::binary);
    if (!in) return json::object();
    const auto v = json::parse(in, nullptr, false);
    return v.is_object() ? v : json::object();
}

void write_titles(const fs::path& dir, const json& extra) {
    json v = read_titles(dir);
    for (auto it = extra.begin(); it != extra.end(); ++it) v[it.key()] = it.value();
    fs::create_directories(dir);
    std::ofstream out(dir / "conversation-titles.json", std::ios::binary | std::ios::trunc);
    out << py_dumps(v, false, false, 2) << '\n';
}

void write_names(const fs::path& dir, const std::string& line) {
    fs::create_directories(dir);
    std::ofstream out(dir / "conversation-names.txt", std::ios::binary | std::ios::trunc);
    out << line << '\n';
}

std::string state_of(const json& titles, const std::string& hash) { return jstr(jget(titles, hash), "title_state"); }

}   // namespace

int main(int argc, char** argv) {
    const bool restart = argc > 1 && std::string(argv[1]) == "restart";
    fs::path dir = fs::temp_directory_path() / "lamina_titles_test";
#ifdef _WIN32
    _putenv_s("LAMINA_CONVERSATION_METADATA_DIR", dir.string().c_str());
#else
    setenv("LAMINA_CONVERSATION_METADATA_DIR", dir.string().c_str(), 1);
#endif
    std::error_code ec;
    if (!restart) {
        fs::remove_all(dir, ec);
        fs::create_directories(dir);
    }

    if (restart) {
        // a second process over the first one's folder: the in-memory state is gone, the disk is the record
        remember_cached_conversation("conv0001");   // generated before: stored done
        remember_cached_conversation("conv0002");   // failed before: stored failed
        remember_cached_conversation("conv0003");   // echoed before: stored failed
        complete_conversation_title("conv0001", "A completed reply.", counted);
        complete_conversation_title("conv0002", "A completed reply.", counted);
        complete_conversation_title("conv0003", "A completed reply.", counted);
        CHECK(generate_calls == 0);
        const json titles = read_titles(dir);
        CHECK(state_of(titles, "conv0001") == "done");
        CHECK(state_of(titles, "conv0002") == "failed");
        CHECK(state_of(titles, "conv0003") == "failed");
        return fails == 0 ? 0 : 1;
    }

    // ---- a manual name ends the conversation's naming for good, even one given after the queueing
    write_names(dir, "manualconv01 My manual name");
    remember_title_prompt(request_with("manualconv01"), messages_with("explain the rival caches in detail"));
    remember_cached_conversation("manualconv01");
    complete_conversation_title("manualconv01", "A completed reply.", counted);
    CHECK(generate_calls == 0);
    CHECK(read_titles(dir).contains("manualconv01") == false);
    {
        const json shown = conversation_display_titles(cache_with({"manualconv01"}));
        CHECK(jstr(shown, "manualconv01") == "My manual name");
    }
    // queued first, named after: the attempt does not run
    remember_title_prompt(request_with("conv0010"), messages_with("summarize the raid battery question"));
    write_names(dir, "conv0010 Named after the queueing");
    remember_cached_conversation("conv0010");
    complete_conversation_title("conv0010", "A completed reply.", counted);
    complete_conversation_title("conv0010", "A completed reply.", counted);
    CHECK(generate_calls == 0);

    // A new conversation gets one attempt after the assistant reply.
    remember_title_prompt(request_with("conv0001"),
                          messages_with("explain the difference between asus rog hero and dark"));
    CHECK(generate_calls == 0);
    generate_return = "Asus ROG Hero and Dark Compared";
    complete_conversation_title("conv0001", "A completed reply.", counted);
    CHECK(generate_calls == 1);
    {
        const json titles = read_titles(dir);
        CHECK(jstr(jget(titles, "conv0001"), "title") == "Asus ROG Hero and Dark Compared");
        CHECK(jstr(jget(titles, "conv0001"), "source") == "model");
        CHECK(state_of(titles, "conv0001") == "done");
        const json shown = conversation_display_titles(cache_with({"conv0001"}));
        CHECK(jstr(shown, "conv0001") == "Asus ROG Hero and Dark Compared");
    }
    // however many times it is queued or completed after: never a second attempt
    remember_cached_conversation("conv0001");
    complete_conversation_title("conv0001", "A completed reply.", counted);
    complete_conversation_title("conv0001", "A completed reply.", counted);
    CHECK(generate_calls == 1);

    // ---- a generation that yields nothing is a stored failure, said and kept: no retry, preview shown
    remember_title_prompt(request_with("conv0002"), messages_with("how do i configure raid on this server board"));
    remember_cached_conversation("conv0002");
    generate_return.clear();
    complete_conversation_title("conv0002", "A completed reply.", counted);
    CHECK(generate_calls == 2);
    complete_conversation_title("conv0002", "A completed reply.", counted);
    remember_cached_conversation("conv0002");
    complete_conversation_title("conv0002", "A completed reply.", counted);
    CHECK(generate_calls == 2);
    {
        const json titles = read_titles(dir);
        CHECK(state_of(titles, "conv0002") == "failed");
        CHECK(!jstr(jget(titles, "conv0002"), "preview").empty());
        const json shown = conversation_display_titles(cache_with({"conv0002"}));
        CHECK(!jstr(shown, "conv0002").empty());   // the preview stands in for the title
    }

    // ---- a model title that echoes the opening is no title: the same stored failure
    const std::string echo_opening = "tell me about the asus rog hero board";
    remember_title_prompt(request_with("conv0003"), messages_with(echo_opening));
    remember_cached_conversation("conv0003");
    generate_return = echo_opening;
    complete_conversation_title("conv0003", "A completed reply.", counted);
    CHECK(generate_calls == 3);
    CHECK(state_of(read_titles(dir), "conv0003") == "failed");

    // ---- a state stored under the client identity's hash (an older build's key) ends the conversation too
    write_titles(dir, json{{sha256_hex("client:conv0004"), {{"title", "Old named title"}, {"title_state", "done"}}}});
    remember_cached_conversation("conv0004");
    complete_conversation_title("conv0004", "A completed reply.", counted);
    CHECK(generate_calls == 3);

    // ---- nothing queued, nothing generated: an unseen conversation, a hash never seen
    complete_conversation_title("conv0099", "A completed reply.", counted);
    remember_cached_conversation("conv0088");
    complete_conversation_title("conv0088", "A completed reply.", counted);
    CHECK(generate_calls == 3);

    // ---- conversation identity: every identifier is the 8-character canonical form
    {
        json r1 = json::object();
        ensure_conversation_id(r1, messages_with("explain the raid battery question"));
        const std::string id1 = jstr(r1, "session_id");
        CHECK(id1.size() == 8);
        CHECK(program::proto::valid_conversation_id(id1));
        CHECK(conversation_hash(r1) == id1);
        // the later turns only append: the identity does not change
        json grown = messages_with("explain the raid battery question");
        grown.push_back(json{{"role", "assistant"}, {"content", "an answer"}});
        grown.push_back(json{{"role", "user"}, {"content", "and the second part of it"}});
        json r2 = json::object();
        ensure_conversation_id(r2, grown);
        CHECK(jstr(r2, "session_id") == id1);
        // another system prompt, another effort: the same identity (it depends on the user's words alone)
        json withsys = json::array({json{{"role", "system"}, {"content", "you are terse"}},
                                    json{{"role", "user"}, {"content", "explain the raid battery question"}}});
        json r3 = json::object();
        ensure_conversation_id(r3, withsys);
        CHECK(jstr(r3, "session_id") == id1);
        // the volatile wrappers a client injects (a date, a reminder) are no part of it: VS Code's boilerplate
        // alone names nothing, and the same words wrapped keep the same identity
        json r4 = json::object();
        ensure_conversation_id(r4, messages_with("<system_reminder>today is Monday</system_reminder>"));
        CHECK(!r4.contains("session_id"));
        json r5 = json::object();
        ensure_conversation_id(
            r5,
            messages_with(
                "<system-reminder> Current date and time: 2026-12-05 </system-reminder>\nexplain the raid battery question"));
        CHECK(jstr(r5, "session_id") == id1);
        // a client's housekeeping turn (its title generator) names no conversation
        json r6 = json::object();
        ensure_conversation_id(
            r6,
            messages_with("Based on the chat history, give this conversation a name.\nKeep it short - 10 words max"));
        CHECK(!r6.contains("session_id"));
        // an 8-character id is Lumina's own convention and passes through untouched
        json r7 = request_with("abcd1234");
        ensure_conversation_id(r7, messages_with("anything at all"));
        CHECK(jstr(r7, "session_id") == "abcd1234");
        CHECK(conversation_hash(r7) == "abcd1234");
        // a longer client id maps to a deterministic 8-character form, stable across calls (normalized on read;
        // the request's own field is left as the client sent it)
        json r8a = request_with("explicit123");
        const std::string canon = conversation_hash(r8a);
        CHECK(canon.size() == 8);
        CHECK(canon != "explicit123");
        ensure_conversation_id(r8a, messages_with("anything at all"));
        json r8b = request_with("explicit123");
        CHECK(conversation_hash(r8b) == canon);   // no re-derivation needed: the ledger holds the mapping
        // a lamina_conversation_id is canonicalized like any other client id
        json r8c = json{{"lamina_conversation_id", "explicit123"}};
        CHECK(conversation_hash(r8c) == canon);
        // a Codex thread's id maps to 8 characters too, stably
        json r9;
        r9["client_metadata"] = json{{"x-codex-turn-metadata", R"({"thread_id":"th1"})"}};
        const std::string codex_id = conversation_hash(r9);
        CHECK(codex_id.size() == 8);
        json r9b;
        r9b["client_metadata"] = json{{"x-codex-turn-metadata", R"({"thread_id":"th1"})"}};
        CHECK(conversation_hash(r9b) == codex_id);
        // collisions: another source already holding the candidate's 8 characters moves this one to its own,
        // and the ledger keeps both apart (the candidate here is taken by a different source on purpose)
        const std::string taken = sha256_hex("opening:collision test").substr(0, 8);
        write_titles(dir, json{{taken, {{"title", "someone else's"}}}});
        std::ofstream reg(dir / "conversation-ids.json", std::ios::binary | std::ios::trunc);
        reg << "{\n  \"" << taken << "\": \"deadbeefdeadbeef\"\n}\n";
        reg.close();
        json rc = json::object();
        ensure_conversation_id(rc, messages_with("collision test"));
        const std::string moved = jstr(rc, "session_id");
        CHECK(moved.size() == 8);
        CHECK(moved != taken);
        json rc2 = json::object();
        ensure_conversation_id(rc2, messages_with("collision test"));
        CHECK(jstr(rc2, "session_id") == moved);   // and stably so
    }

    // ---- the server's own title GEN (and a summary's) is no conversation: never queued, never attempted,
    // across restarts too - the loop that minted the 2026-12-05 anonymous pills fed one back as a conversation
    {
        json r = json::object();
        r["session_id"] = "titlgen1";
        remember_title_prompt(
            r,
            messages_with(
                "Based on the chat history, give this conversation a name. Use the first user message to identify the main topic or goal."));
        remember_cached_conversation("titlgen1");
        complete_conversation_title("titlgen1", "A completed reply.", counted);
        CHECK(generate_calls == 3);
        const json titles = read_titles(dir);
        CHECK(!titles.contains("titlgen1"));
        // the same with the instruction's own fence, and a summary's lead
        json r2 = json::object();
        r2["session_id"] = "titlgen2";
        remember_title_prompt(
            r2,
            messages_with(
                "Here's the conversation:\n\n```\nname this\n```\n\nName this conversation. Use English. Only give the name, nothing else.\n\nThe name is:"));
        remember_cached_conversation("titlgen2");
        complete_conversation_title("titlgen2", "A completed reply.", counted);
        CHECK(generate_calls == 3);
        json r3 = json::object();
        r3["session_id"] = "sumgen01";
        remember_title_prompt(r3, messages_with("Summarize the conversation so far"));
        remember_cached_conversation("sumgen01");
        complete_conversation_title("sumgen01", "A completed reply.", counted);
        CHECK(generate_calls == 3);
    }

    // ---- the derived identity titles like any other: queued once, one attempt, persisted
    {
        json r = json::object();
        ensure_conversation_id(r, messages_with("how do i configure raid on this server board"));
        const std::string hash = conversation_hash(r);
        CHECK(hash.size() == 8);
        remember_title_prompt(r, messages_with("how do i configure raid on this server board"));
        remember_cached_conversation(hash);
        generate_return = "RAID Configuration Guide";
        complete_conversation_title(hash, "A completed reply.", counted);
        const int calls = generate_calls;
        CHECK(calls == 4);
        complete_conversation_title(hash, "A completed reply.", counted);
        remember_cached_conversation(hash);
        CHECK(generate_calls == calls);
        const json titles = read_titles(dir);
        CHECK(jstr(jget(titles, hash), "title") == "RAID Configuration Guide");
        CHECK(state_of(titles, hash) == "done");
    }

    // ---- the shutdown report's title lookup keys on the conversation's stable 8-character id: a generated
    // title, a manual name over it, and nothing invented for a conversation the metadata has not named
    {
        write_titles(
            dir, json{{"abcd1234",
                       json{{"title", "Cartography of Tidal Moons"}, {"source", "model"}, {"title_state", "done"}}}});
        write_names(dir, "wxyz9876 My manual rename");
        CHECK(shutdown_title_for("abcd1234", "abcd1234") == "Cartography of Tidal Moons");
        CHECK(shutdown_title_for("wxyz9876", "wxyz9876") == "My manual rename");
        // the candidate's two forms agree: the id and the client's own id are the same conversation
        CHECK(shutdown_title_for("abcd1234", "client-id-ignored") == "Cartography of Tidal Moons");
        CHECK(shutdown_title_for("zzzz0000", "zzzz0000").empty());   // unnamed: the report shows the id
    }

    // ---- an API-set name shows on the cache card: /api/conversation-name writes the manual store, and
    // conversation_display_titles must read it ahead of a generated title - without that the card kept the
    // generated title after a rename (the 2026-12-05 stale-name check); clearing it falls back
    {
        write_titles(dir, json{{"disp0001",
                                json{{"title", "Old Generated Title"}, {"source", "model"}, {"title_state", "done"}}}});
        const std::string renamed = "Renamed via API";
        conversation_title("disp0001", &renamed);
        const json shown = conversation_display_titles(cache_with({"disp0001"}));
        CHECK(jstr(shown, "disp0001") == "Renamed via API");
        CHECK(shutdown_title_for("disp0001", "disp0001") == "Renamed via API");
        const std::string cleared;
        conversation_title("disp0001", &cleared);
        const json shown2 = conversation_display_titles(cache_with({"disp0001"}));
        CHECK(jstr(shown2, "disp0001") == "Old Generated Title");
    }

    // ---- an injected standing prompt that a client delivers as a user turn names no conversation: the title and
    // the derived identity come from the user's REAL first message.  The observed payload: a model with no system
    // slot gets Lumina's standing instructions as the first user turn, and the titler named the chats after them -
    // and the same opening seeded the conversation's identity.
    {
        const std::string standing =
            "# System Instructions\n\nYou are a rigorous, independent-minded AI assistant. Accuracy, reasoning, "
            "brevity - in that order.\n\n## 1. Verification Gates\n\n**Gate 1 - Transcribe, don't recall.** Every "
            "number in prose must be copied from tool output earlier in this response chain.\n";
        const std::string real = "why does my router drop the 5ghz band at night";
        // the standing prompt's id, as the same words alone name a conversation: the payload must derive THAT
        json alone = json::object();
        ensure_conversation_id(alone, messages_with(real));
        const std::string real_id = jstr(alone, "session_id");
        CHECK(real_id.size() == 8);

        // (a) bare: the client flipped the role and sent the instructions as they stand (the shipped damage)
        json bare = json::array();
        bare.push_back(json{{"role", "user"}, {"content", standing}});
        bare.push_back(json{{"role", "assistant"}, {"content", "Understood."}});
        bare.push_back(json{{"role", "user"}, {"content", real}});
        json r = json::object();
        ensure_conversation_id(r, bare);
        CHECK(jstr(r, "session_id") == real_id);
        // ... and the title is generated from the real request, not from the instructions
        json rq = request_with("stand001");
        remember_title_prompt(rq, bare);
        remember_cached_conversation("stand001");
        generate_return = "Router 5GHz Band Drops";
        const int calls = generate_calls;
        complete_conversation_title("stand001", "A completed reply.", captured);
        CHECK(generate_calls == calls + 1);
        CHECK(seen_opening == real);
        CHECK(!seen_opening.starts_with("# System Instructions"));
        CHECK(seen_instruction.find("give this conversation a name") != std::string::npos);
        {
            const json titles = read_titles(dir);
            CHECK(jstr(jget(titles, "stand001"), "title") == "Router 5GHz Band Drops");
            CHECK(state_of(titles, "stand001") == "done");
            CHECK(jstr(jget(titles, "stand001"), "source") == "model");
        }
        // the standing prompt alone names nothing: never queued, never attempted
        json r2 = request_with("stand002");
        remember_title_prompt(r2, messages_with(standing));
        remember_cached_conversation("stand002");
        complete_conversation_title("stand002", "A completed reply.", captured);
        CHECK(generate_calls == calls + 1);
        CHECK(!read_titles(dir).contains("stand002"));

        // (b) fenced with the tag already in use (Lumina's landed change): the wrapper goes whole, and only the
        // user's own words are left - merged into one turn by the client's sequencer, or standing on its own
        const std::string fenced = "<system-reminder>\n" + standing + "</system-reminder>";
        json merged = json::array({json{{"role", "user"},
                                        {"content", json::array({json{{"type", "text"}, {"text", fenced}},
                                                                 json{{"type", "text"}, {"text", real}}})}}});
        json r3 = json::object();
        ensure_conversation_id(r3, merged);
        CHECK(jstr(r3, "session_id") == real_id);
        json r4 = json::array({json{{"role", "user"}, {"content", fenced}},
                               json{{"role", "user"}, {"content", real}}});
        json r5 = json::object();
        ensure_conversation_id(r5, r4);
        CHECK(jstr(r5, "session_id") == real_id);
        json r6 = json::object();
        ensure_conversation_id(r6, messages_with(fenced));   // nothing but the wrapper: names nothing
        CHECK(!r6.contains("session_id"));

        // (c) fenced with the dedicated tag, if the coordinated change lands: either alone must be safe
        const std::string tagged = "<standing_prompt>\n" + standing + "</standing_prompt>";
        json r7 = json::object();
        ensure_conversation_id(r7, json::array({json{{"role", "user"}, {"content", tagged}},
                                                json{{"role", "user"}, {"content", real}}}));
        CHECK(jstr(r7, "session_id") == real_id);
        json r8 = json::object();
        ensure_conversation_id(r8, messages_with(tagged));
        CHECK(!r8.contains("session_id"));
        // the wrapper closed and the user's words after it: the envelope goes whole, the request is what is left
        json r9 = json::object();
        ensure_conversation_id(r9, messages_with(tagged + "\n" + real));
        CHECK(jstr(r9, "session_id") == real_id);

        // (d) the rule is not a heading ban: the user's own '#' turn still names the conversation, and so does a
        // heading that only reads like a standing prompt's
        json r10 = json::object();
        ensure_conversation_id(r10, messages_with("# Notes\n\n" + real));
        CHECK(jstr(r10, "session_id") != real_id);
        CHECK(jstr(r10, "session_id").size() == 8);
        json r11 = json::object();
        ensure_conversation_id(r11, messages_with("# System prompt engineering questions\n\n" + real));
        CHECK(jstr(r11, "session_id") != real_id);
        json r12 = json::object();
        ensure_conversation_id(r12, messages_with("## SYSTEM INSTRUCTIONS\n\n" + standing));
        CHECK(!r12.contains("session_id"));   // any heading level, any case
    }

    // A generic request remains untitled until the answer exists.
    remember_title_prompt(request_with("story001"), messages_with("tell me a story"));
    const int story_calls = generate_calls;
    complete_conversation_title("story001", "", captured);
    CHECK(generate_calls == story_calls);
    CHECK(conversation_title("story001").empty());
    CHECK(jstr(conversation_display_titles(cache_with({"story001"})), "story001") == "Untitled");
    generate_return = "A Story About a Lion";
    complete_conversation_title("story001", "A lion named Leo explored the savannah.", captured);
    CHECK(generate_calls == story_calls + 1);
    CHECK(seen_opening == "tell me a story");
    CHECK(seen_reply.find("lion named Leo") != std::string::npos);
    CHECK(conversation_title("story001") == "A Story About a Lion");
    CHECK(jstr(conversation_display_titles(cache_with({"story001"})), "story001") == "A Story About a Lion");
    complete_conversation_title("story001", "Another reply.", captured);
    CHECK(generate_calls == story_calls + 1);
    return fails == 0 ? 0 : 1;
}
