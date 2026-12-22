// engines/glimmer-turbo/lamina-hooks.h - what the adapter hands to turbo's server core, through the few lines of
// lamina-hooks.patch. With nothing handed over (or built without LAMINA_HOOKS), turbo runs as its author ships it.
#pragma once

#include <cstddef>
#include <cstdint>

struct mtmd_context;

struct lamina_server_hooks {
    /// a streamed token that ends inside a UTF-8 character is sent at once, with no text (turbo: never sent, its text
    /// joins the next token's)
    bool every_token = false;

    /// the chat a SLOT_SAVE task writes or a SLOT_RESTORE task reads, in memory in place of a file. `data` null on a
    /// save: only its size is counted
    struct chat_memory {
        uint8_t* data = nullptr;
        size_t size = 0;   ///< the room at `data`; after a save, the bytes the chat takes
    };
    chat_memory* chat = nullptr;

    /// a SLOT_SAVE task with this set hands turbo's picture reader over, and does nothing else
    mtmd_context** pictures = nullptr;
};

inline lamina_server_hooks g_lamina_hooks;
