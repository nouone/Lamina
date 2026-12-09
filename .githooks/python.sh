#!/bin/sh
# The hooks' Python (the clone's .venv's, else the PATH's) running a tool of the clone with the rest of the arguments:
#   sh .githooks/python.sh tools/lint.py --staged
root=$(git rev-parse --show-toplevel) || exit 1
tool=$1
shift
for py in "$root/.venv/Scripts/python.exe" "$root/.venv/bin/python" "$(command -v python3)" "$(command -v python)"; do
    if [ -n "$py" ] && [ -x "$py" ]; then
        exec "$py" -I "$root/$tool" "$@"
    fi
done
echo "$tool: no Python" >&2
exit 1
