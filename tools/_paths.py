"""tools/_paths.py - where the tools find llama.cpp's gguf-py: $LAMINA_GGUF_PY (a gguf-py folder), else the copy in
third_party/gguf-py (its VERSION.txt).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]


def gguf_py() -> str:
    return os.environ.get("LAMINA_GGUF_PY") or str(ENGINE / "third_party" / "gguf-py")


def add_gguf_py() -> None:
    p = gguf_py()
    if p not in sys.path:
        sys.path.insert(0, p)
