# Contributing to Lamina

Issues and pull requests are welcome, AI-assisted ones too. Whoever submits a change answers for it: be able to explain
every line of it, and show what you ran.

## Reporting a problem

Search the [issues](https://github.com/eddoursul/Lamina/issues) first, closed ones too. A report says:

- what you did (the request, the command), what you expected and what happened, with the exact error;
- the commit (`git rev-parse --short HEAD`), the output of `lamina check -m MODEL.gguf`, and the config's `args` if you
  changed them;
- the engine's log (the config's `log`) and the server's output, with keys and private text removed;
- whether you saw it happen or found it by reading the code (then say so: "not reproduced").

[TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) has the common problems.

## Pull requests

Against `main`, one problem per pull request. Say what it fixes or adds, why this way, and what it does not do; link
the issue when there is one. For a large change or a new default, open an issue first.

- **The model stays the model.** Lamina computes every routed expert and every row; changes that approximate the model
  to gain speed (skipping experts, cutting rows) are not taken. Changes that round differently are, with their
  agreement measured (below).
- **Options for one kind of hardware are off by default.** A feature that pays on some PCs only (a RAM layout, a pair
  of GPUs, a link) goes behind an option, measured on the hardware it is for.
- **The engine's output.** Show what a change does to it. A change meant to keep the arithmetic is checked bitwise:
  the verify windows' hashes (`--window-hashes`) on a fixed text (`--spec-follow`, the token ids of a continuation;
  `--adapt-every 0` and a fixed `--expert-cache N`) before and after. A change of rounding is measured against
  llama.cpp: next-token distributions (`--window-logits`) along llama.cpp's own greedy text, mean KL and argmax
  agreement, beside the distance between llama.cpp's CPU and CUDA backends ([COMPARISON.md](docs/COMPARISON.md)).
- **Speed.** Before and after on the same PC and the same fixed text, several runs in both orders, with every changed
  setting named; the runs themselves, not only the best. Long prompts and long conversations come first: a gain on
  short texts alone does not decide a default.
- **Tests.** The engine builds without warnings (GitHub's builds take `-DLAMINA_WERROR=ON`: a C++ warning, or one of
  nvcc's, is an error); the test suite builds with `build.bat native -DLAMINA_BUILD_TESTS=ON` (`./build.sh native
  -DLAMINA_BUILD_TESTS=ON`) and runs with `ctest --test-dir build`. The server's and the tools' tests run from the
  clone's folder: `python -m unittest discover -s tests/server` (with `LAMINA_TEST_GGUF` naming a Flash-Next GGUF, its
  first shard or its metadata alone, `python tools/gguf_header.py <file or URL> <out.gguf>`: the server answers
  recorded requests on a mock engine; `python tests/server/test_http.py --ab OLD NEW` compares two builds' answers) and
  `python -m unittest discover -s tools -p "test_*.py"` (with `requirements.txt` installed). GitHub builds each pull
  request for Windows and Linux on x64 and arm64 and runs the tests that need no GPU (`ctest -L cpu`), the tools' tests
  and the server's there (`.github/workflows/build.yml`); the GPU tests are for you to run.
- **Formatting and checks.** The C, C++ and CUDA sources are laid out as [.clang-format](.clang-format) says, by the
  clang-format version `requirements-lint.txt` pins with the other checks' tools (`pip install -r
  requirements-lint.txt`; another version lays some lines out or reports differently): `python tools/format.py` formats
  every tracked source in place, or the files it is given. `python tools/lint.py` checks the layout, Python's errors
  (ruff, as [ruff.toml](ruff.toml) selects: undefined and unused names, syntax errors; not the style), the shell
  scripts (shellcheck), the workflows (actionlint), the web app's JavaScript (`node --check`) and the Markdown files'
  relative links, as GitHub does for each
  push and pull request; `git config core.hooksPath .githooks` runs it on each commit's staged files (`--staged`) and
  checks each commit message's lengths (`tools/commit_msg.py`).
  Vendored code (`third_party/`, `src/server/vendor/`) keeps the layout of where it comes from. A table or a macro
  that clang-format would lay out worse than the code has it stays between `// clang-format off` and
  `// clang-format on`. `git config blame.ignoreRevsFile .git-blame-ignore-revs` makes
  `git blame` look past the commit that first formatted the code (GitHub's blame does on its own).
- **Commit messages.** A subject of 100 characters at most, in the imperative ("Fix ...", "Add ..."), then a blank line
  and a body of one short paragraph, 400 characters at most: what changed and why, and what it measured.
- **Docs** describe what is, not what changed: update the ones your change makes wrong.

Report what you ran as passed, failed or not run, with the commands and the hardware. Never submit measurements,
logs or test results you did not get yourself.
