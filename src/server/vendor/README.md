# llama.cpp's Jinja and JSON, vendored

`jinja/` (llama.cpp's `common/jinja/`) and `common/` (its `common/json.cpp`, `json.h`, `unicode.cpp` and `unicode.h`)
are llama.cpp's at v1.1.1 (1579b02545274244eb159d204218d8dfab37baf0), under its MIT license
([LICENSE-llama.cpp](LICENSE-llama.cpp)). The files are that release's byte for byte but one, which carries the
server's change:

- `common/json.cpp`: `JSON_ASSERT` without ggml: the same check, a message and an abort.
