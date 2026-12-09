"""Tests for tools/commit_msg.py: a message's subject and body as git keeps them, and their lengths.  Needs git.

    python -m unittest tools.test_commit_msg
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import commit_msg as C  # noqa: E402

SUBJECT = "Fix a thing"


def message(subject: str, body: str = "") -> str:
    return f"{subject}\n\n{body}\n" if body else f"{subject}\n"


class Cleanup(unittest.TestCase):
    def test_comments_dropped_when_edited(self):
        text = "# a comment\nSubject  \n\n\n\nBody line\n# Please enter the commit message\n"
        self.assertEqual(C.cleanup(text, edited=True), "Subject\n\nBody line\n")

    def test_comments_kept_without_editor(self):
        self.assertEqual(C.cleanup("Subject\n\n#1 is fixed\n", edited=False), "Subject\n\n#1 is fixed\n")

    def test_scissors_cut(self):
        text = "Subject\n\nBody\n# ------------------------ >8 ------------------------\ndiff --git a/x b/x\n"
        self.assertEqual(C.cleanup(text, edited=True), "Subject\n\nBody\n")


class Split(unittest.TestCase):
    def test_first_paragraph_joined(self):
        self.assertEqual(C.split("One\ntwo\n\nBody\nmore\n"), ("One two", "Body\nmore"))

    def test_no_body(self):
        self.assertEqual(C.split("Subject\n"), ("Subject", ""))


class Lengths(unittest.TestCase):
    def test_at_the_limits(self):
        self.assertEqual(C.problems(message("s" * C.SUBJECT_MAX, "b" * C.BODY_MAX)), [])

    def test_subject_over(self):
        found = C.problems(message("s" * (C.SUBJECT_MAX + 1)))
        self.assertEqual(len(found), 1)
        self.assertIn(f"this one {C.SUBJECT_MAX + 1}", found[0])

    def test_wrapped_subject_counts_whole(self):
        half = "s" * (C.SUBJECT_MAX // 2)
        self.assertEqual(len(C.problems(f"{half}\n{half}\n")), 1)

    def test_body_over_counts_line_breaks(self):
        body = "\n".join(["b" * (C.BODY_MAX // 3)] * 3)   # BODY_MAX letters and 2 line breaks
        self.assertEqual(len(C.problems(message(SUBJECT, body))), 1)
        self.assertEqual(C.problems(message(SUBJECT, body[:-2])), [])


class Main(unittest.TestCase):
    def run_main(self, text: str, editor: str) -> int:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "COMMIT_EDITMSG"
            path.write_text(text, encoding="utf-8")
            with mock.patch.object(sys, "argv", ["commit_msg.py", str(path)]), \
                    mock.patch.dict(os.environ, {"GIT_EDITOR": editor}), mock.patch("sys.stderr"):
                return C.main()

    def test_comment_lines_count_without_editor(self):
        text = message(SUBJECT, "# " + "c" * C.BODY_MAX)
        self.assertEqual(self.run_main(text, "vim"), 0)
        self.assertEqual(self.run_main(text, C.NO_EDITOR), 1)


if __name__ == "__main__":
    unittest.main()
