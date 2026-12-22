/* include/lamina/engine_socket.h - Lamina's engine socket: the C interface an engine DLL provides.
 *
 * The DLL exports one function, lamina_engine_entry(abi), which returns its table of functions (NULL: it does not speak
 * that ABI). Lamina hands the engine everything it needs: the settings, the GPU, where log lines go and who to tell of
 * a fault. The engine looks nothing up in Lamina, and Lamina's server knows nothing of the engine but this file.
 *
 * It works with token ids. The chat format, the APIs, the console, the Monitor and the store of saved conversations
 * are Lamina's.
 *
 * Plain C, so that the DLL and Lamina need not share a compiler or a C runtime: no memory crosses to be freed on the
 * other side, no exception crosses, every struct begins with its size (a field added later is past an older one's).
 * Strings are UTF-8. Every function but cancel() is called from one thread at a time.
 */
#ifndef LAMINA_ENGINE_SOCKET_H
#define LAMINA_ENGINE_SOCKET_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LAMINA_ENGINE_ABI 1
#define LAMINA_ENGINE_ENTRY "lamina_engine_entry"

typedef enum {
    LAMINA_LOG_DEBUG = 0,
    LAMINA_LOG_INFO = 1,   /* the engine's detail: Lamina's log file */
    LAMINA_LOG_WARN = 2,   /* the user should know: the console too */
    LAMINA_LOG_ERROR = 3
} lamina_log_level;

/* what Lamina gives the engine; it stays valid until unload() returns */
typedef struct {
    uint32_t size;
    void* user;
    /* one line, without its newline; any thread */
    void (*log)(void* user, int32_t level, const char* text);
    /* the engine cannot go on (a GPU error). Called on the failing thread, which must then never return to the engine's
     * code: the engine parks it. Every call after this one fails, and only a new process starts the engine again */
    void (*fault)(void* user, const char* text);
    /* loading's progress, 0 to 1; 0 returned: stop loading */
    int32_t (*loading)(void* user, float progress);
} lamina_engine_host;

typedef struct {
    uint32_t size;
    int32_t argc;               /* the model's settings in Lamina's spelling (--native FILE, --max-context N, --drafter
                                 * FILE, --lora FILE, --lora-scaled FILE:SCALE, --kv q8_0...), then the engine's own */
    const char* const* argv;
    int32_t envc;               /* NAME=value pairs the engine reads as its environment, set before it starts */
    const char* const* envv;
    int32_t gpu;                /* the GPU to use, its index in PCI bus order; the engine touches no other */
} lamina_engine_config;

typedef struct {
    uint32_t size;
    int64_t context;            /* tokens a conversation may hold */
    int64_t vocab;
    const int32_t* stop_ids;    /* the tokens an answer ends with; valid until unload() */
    int32_t n_stop_ids;
    int32_t picture_id;         /* the token a picture's places in a prompt hold; below 0: it takes no pictures */
} lamina_engine_info;

typedef struct {
    int32_t id;
    float bias;                 /* -INFINITY: never */
} lamina_engine_bias;

typedef struct {
    int32_t adapter;            /* its place among the loaded ones */
    float scale;
} lamina_engine_lora;

/* a picture: its pixels, and its `n` places in the prompt's ids from `at` on (picture_places() many) */
typedef struct {
    int64_t at;
    int64_t n;
    int32_t width, height;
    const uint8_t* rgb;         /* width x height x 3 bytes, the rows from the top */
    uint64_t key;               /* the same picture's, whenever it is sent */
} lamina_engine_picture;

typedef struct {
    uint32_t size;
    const int32_t* ids;
    int64_t n_ids;
    int64_t max_new;
    float temperature;          /* 0: the likeliest token */
    float top_p;
    float min_p;
    int32_t top_k;              /* 0: all */
    float repeat_penalty;       /* 1: none */
    float presence_penalty;
    float frequency_penalty;
    int32_t penalty_window;     /* the last tokens the penalties look at */
    int32_t has_seed;
    uint32_t seed;
    const lamina_engine_bias* biases;
    int32_t n_biases;
    const lamina_engine_lora* loras;   /* the scales for this request; none: as loaded */
    int32_t n_loras;
    const lamina_engine_picture* pictures;
    int32_t n_pictures;
    void* user;
    /* the prompt's tokens reused, read so far and in all; before the first token */
    void (*on_prompt)(void* user, int64_t reused, int64_t read, int64_t total, double ms);
    /* the answer's next token, the stop token included; 0 returned: end the answer */
    int32_t (*on_token)(void* user, int32_t id);
} lamina_engine_request;

typedef enum {
    LAMINA_FINISH_STOP = 0,     /* a stop token */
    LAMINA_FINISH_LENGTH = 1,   /* max_new, or the context is full */
    LAMINA_FINISH_CANCEL = 2
} lamina_engine_finish;

typedef struct {
    uint32_t size;
    int32_t finish;
    int64_t generated;
    int64_t prompt;
    int64_t reused;
    double prompt_ms;
    double decode_ms;
    int64_t drafts_offered;
    int64_t drafts_accepted;
} lamina_engine_result;

typedef struct lamina_engine lamina_engine;

/* Functions return 0 for success; else `err` (of `err_size` bytes) holds the reason in the user's words. */
typedef struct {
    uint32_t size;
    uint32_t abi;
    const char* name;
    const char* version;

    int32_t (*load)(const lamina_engine_host* host, const lamina_engine_config* config, lamina_engine** out, char* err,
                    size_t err_size);
    /* everything on the GPU and in RAM goes back; the DLL stays loaded and load() may follow */
    void (*unload)(lamina_engine* e);
    int32_t (*info)(lamina_engine* e, lamina_engine_info* out);
    int32_t (*generate)(lamina_engine* e, const lamina_engine_request* req, lamina_engine_result* out, char* err,
                        size_t err_size);
    /* ends the running generate() soon; any thread */
    void (*cancel)(lamina_engine* e);

    /* The conversation the engine holds, between requests: its token ids, the K/V cache, the points it can go back to
     * and the drafter's own state, as one block of bytes only this engine reads. Lamina keeps the blocks, in RAM and on
     * disk. NULL for an engine that cannot give its state.
     * kv_size: the bytes kv_get needs now, and the tokens the engine holds (`tokens`, which may be NULL)
     * kv_get: a copy into `data`, which has room for `size`; `written`: its bytes. The engine keeps its own
     * kv_set: a block from kv_get replaces what the engine holds; a failure leaves it empty
     * kv_clear: the engine holds nothing */
    int32_t (*kv_size)(lamina_engine* e, uint64_t* bytes, int64_t* tokens, char* err, size_t err_size);
    int32_t (*kv_get)(lamina_engine* e, void* data, uint64_t size, uint64_t* written, char* err, size_t err_size);
    int32_t (*kv_set)(lamina_engine* e, const void* data, uint64_t size, char* err, size_t err_size);
    void (*kv_clear)(lamina_engine* e);

    /* how many places in a prompt a picture of this size takes; NULL where it takes no pictures */
    int32_t (*picture_places)(lamina_engine* e, int32_t width, int32_t height, int64_t* places, char* err,
                              size_t err_size);
} lamina_engine_api;

typedef const lamina_engine_api* (*lamina_engine_entry_fn)(uint32_t abi);

#ifdef __cplusplus
}
#endif
#endif
