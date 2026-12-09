#!/usr/bin/env python3
"""A commit message's lengths, checked by the commit-msg hook (.githooks/commit-msg): a subject of 100 characters at
most and a body of 400 at most, as git keeps them: the message cleaned up as git commit's default does (git
stripspace; comments dropped when an editor ran; git commit -v's diff below the scissors line not read).  The subject
is git's (%s): the first paragraph, its lines joined by a space; the body (%b) the rest.

    python tools/commit_msg.py FILE

Exit 1 with each problem named.  The standard library alone, Python 3.8 or later.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

SUBJECT_MAX = 100
BODY_MAX = 400
SCISSORS = re.compile(r"^\S+ -+ >8 -+$", re.M)
NO_EDITOR = ":"   # the GIT_EDITOR git gives its hooks when no editor runs (-m, -F, --no-edit)


def cleanup(text: str, edited: bool) -> str:
    """the message as git commit keeps it by default; bytes through the pipe, which text mode would give CRLF ends"""
    args = ["git", "stripspace"] + (["--strip-comments"] if edited else [])
    cut = SCISSORS.split(text, maxsplit=1)[0]
    out = subprocess.run(args, input=cut.encode("utf-8"), capture_output=True, check=True).stdout
    return out.decode("utf-8", errors="replace")


def split(message: str) -> tuple[str, str]:
    """a cleaned-up message's subject and body, as git log's %s and %b"""
    head, _, body = message.strip("\n").partition("\n\n")
    return " ".join(head.split("\n")), body


def problems(message: str) -> list[str]:
    subject, body = split(message)
    found = []
    if len(subject) > SUBJECT_MAX:
        found.append(f"a subject of {SUBJECT_MAX} characters at most, this one {len(subject)} (the first paragraph, "
                     f"its lines joined; the rest goes in the body, after a blank line): {subject}")
    if len(body) > BODY_MAX:
        found.append(f"a body of {BODY_MAX} characters at most, this one {len(body)}")
    return found


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__.split("\n\n", 1)[1], file=sys.stderr)
        return 2
    text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
    found = problems(cleanup(text, os.environ.get("GIT_EDITOR") != NO_EDITOR))
    for p in found:
        print(f"commit-msg: {p}", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
