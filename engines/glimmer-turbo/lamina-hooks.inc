// engines/glimmer-turbo/lamina-hooks.inc - lamina-hooks.h's work, included in the body of turbo's server_context_impl
// (lamina-hooks.patch): members that need turbo's private types and nothing else of its file.

    struct lamina_writer {
        uint8_t * data;
        size_t    room;
        size_t    n = 0;
        void put(const void * src, size_t size) {
            if (data && n + size <= room) {
                memcpy(data + n, src, size);
            }
            n += size;
        }
        template <typename Buf> void put_buf(const Buf & b) {
            const uint64_t size = b.size();
            put(&size, sizeof size);
            if (size) {
                put(b.data(), size);
            }
        }
        // a context's state, straight into its place
        void put_state(llama_context * ctx, llama_seq_id seq) {
            const uint64_t size = ctx ? llama_state_seq_get_size_ext(ctx, seq, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
            put(&size, sizeof size);
            if (size && data && n + size <= room &&
                llama_state_seq_get_data_ext(ctx, data + n, size, seq, LLAMA_STATE_SEQ_FLAGS_NONE) != size) {
                throw std::runtime_error("the chat's state could not be read");
            }
            n += size;
        }
    };

    struct lamina_reader {
        const uint8_t * data;
        size_t          size;
        size_t          n = 0;
        const uint8_t * take(size_t bytes) {
            if (bytes > size - n) {
                throw std::runtime_error("the saved chat is incomplete");
            }
            const uint8_t * at = data + n;
            n += bytes;
            return at;
        }
        template <typename T> T get() {
            T v;
            memcpy(&v, take(sizeof v), sizeof v);
            return v;
        }
        template <typename Buf> void get_buf(Buf & b) {
            const uint64_t bytes = get<uint64_t>();
            const uint8_t * at   = take(bytes);
            b.resize(bytes);
            if (bytes) {
                memcpy(b.data(), at, bytes);
            }
        }
    };

    static constexpr uint32_t LAMINA_CHAT_MAGIC = 0x3143434c; // "LCC1"

    // tokens, the model's K/V, the checkpoints, the drafter's K/V and state
    void lamina_chat_save(server_slot & slot, lamina_server_hooks::chat_memory & mem) {
        lamina_writer w{ mem.data, mem.size };
        w.put(&LAMINA_CHAT_MAGIC, sizeof LAMINA_CHAT_MAGIC);
        w.put_buf(slot.prompt.tokens.serialize());
        const size_t at_kv = w.n;
        w.put_state(ctx_tgt, slot.id);
        const size_t at_checkpoints = w.n;
        const uint32_t count = (uint32_t) slot.prompt.checkpoints.size();
        w.put(&count, sizeof count);
        for (const auto & c : slot.prompt.checkpoints) {
            w.put(&c->n_tokens, sizeof c->n_tokens);
            w.put(&c->pos_min, sizeof c->pos_min);
            w.put(&c->pos_max, sizeof c->pos_max);
            w.put_buf(c->data_tgt);
            w.put_buf(c->data_dft);
            w.put_buf(c->data_spec);
        }
        const size_t at_drafter = w.n;
        w.put_state(slot_can_use_draft_ctx(slot) ? ctx_dft : nullptr, slot.id);
        std::vector<uint8_t> state;
        common_speculative_get_state(spec.get(), slot.id, state);
        w.put_buf(state);
        if (mem.data && w.n > mem.size) {
            throw std::runtime_error("the memory for the chat is too small");
        }
        mem.size = w.n;
        SRV_INF("chat of %zu tokens: K/V %zu bytes, %u checkpoints %zu, drafter %zu\n", slot.prompt.tokens.size(),
                at_checkpoints - at_kv, count, at_drafter - at_checkpoints, w.n - at_drafter);
    }

    void lamina_chat_load(server_slot & slot, const lamina_server_hooks::chat_memory & mem) {
        slot.prompt_clear();
        lamina_reader r{ mem.data, mem.size };
        if (r.get<uint32_t>() != LAMINA_CHAT_MAGIC) {
            throw std::runtime_error("the saved chat is not one of this engine's");
        }
        std::vector<char> packed;
        r.get_buf(packed);
        llama_tokens words(packed.size() / sizeof(llama_token));
        memcpy(words.data(), packed.data(), words.size() * sizeof(llama_token));
        server_tokens tokens = server_tokens::deserialize(words, mctx != nullptr);
        if (tokens.size() > (size_t) slot.n_ctx) {
            throw std::runtime_error("the saved chat is longer than the context");
        }
        const uint64_t bytes = r.get<uint64_t>();
        if (llama_state_seq_set_data_ext(ctx_tgt, r.take(bytes), bytes, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != bytes) {
            throw std::runtime_error("the saved chat does not fit this model's settings");
        }
        slot.prompt.tokens = std::move(tokens);
        for (uint32_t i = r.get<uint32_t>(); i > 0; --i) {
            auto c = std::make_shared<common_prompt_checkpoint>();
            c->id_task  = -1;
            c->n_tokens = r.get<decltype(c->n_tokens)>();
            c->pos_min  = r.get<llama_pos>();
            c->pos_max  = r.get<llama_pos>();
            r.get_buf(c->data_tgt);
            r.get_buf(c->data_dft);
            r.get_buf(c->data_spec);
            slot.prompt.checkpoints.push_back(std::move(c));
        }
        // without its state the drafter starts empty, as after a new prompt
        const uint64_t dft = r.get<uint64_t>();
        const uint8_t * at = r.take(dft);
        if (dft && slot_can_use_draft_ctx(slot)) {
            if (llama_state_seq_set_data_ext(ctx_dft, at, dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                return;
            }
        }
        std::vector<uint8_t> state;
        r.get_buf(state);
        if (!state.empty()) {
            common_speculative_set_state(spec.get(), slot.id, state);
        }
    }

    // true: the task was a chat's save or load in memory, and is done
    bool lamina_chat_task(const server_task & task) {
        const bool save = task.type == SERVER_TASK_TYPE_SLOT_SAVE;
        if (save && g_lamina_hooks.pictures) {
            *g_lamina_hooks.pictures = mctx;
            auto res = std::make_unique<server_task_result_slot_save_load>();
            res->id  = task.id;
            queue_results.send(std::move(res));
            return true;
        }
        if (!g_lamina_hooks.chat || (!save && task.type != SERVER_TASK_TYPE_SLOT_RESTORE)) {
            return false;
        }
        server_slot * slot = get_slot_by_id(task.slot_action.id_slot);
        if (!slot || slot->is_processing()) {
            send_error(task, "the engine is busy with a request", ERROR_TYPE_UNAVAILABLE);
            return true;
        }
        try {
            if (save) {
                lamina_chat_save(*slot, *g_lamina_hooks.chat);
            } else {
                lamina_chat_load(*slot, *g_lamina_hooks.chat);
            }
        } catch (const std::exception & e) {
            if (!save) {
                slot->prompt_clear();
            }
            send_error(task, e.what(), ERROR_TYPE_SERVER);
            return true;
        }
        auto res = std::make_unique<server_task_result_slot_save_load>();
        res->id       = task.id;
        res->id_slot  = slot->id;
        res->is_save  = save;
        res->n_tokens = slot->prompt.tokens.size();
        res->n_bytes  = g_lamina_hooks.chat->size;
        res->t_ms     = 0;
        queue_results.send(std::move(res));
        return true;
    }

    void lamina_held_token(server_slot & slot, completion_token_output token) {
        if (g_lamina_hooks.every_token && slot.task->params.stream) {
            token.text_to_send.clear();
            send_partial_response(slot, token, false);
        }
    }
