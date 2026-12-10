#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pinned pretrained weight manifest tests."""
from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.download_weights import EXPECTED, FILES, matches_sha256  # noqa: E402


class TestWeightManifest(unittest.TestCase):
    def test_every_download_has_a_pinned_digest(self):
        self.assertEqual(set(EXPECTED), set(FILES))
        self.assertTrue(all(len(digest) == 64 for digest in EXPECTED.values()))

    def test_hash_matching_rejects_corrupt_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.pt"
            path.write_bytes(b"trusted")
            digest = hashlib.sha256(b"trusted").hexdigest()
            self.assertTrue(matches_sha256(path, digest))
            path.write_bytes(b"corrupt")
            self.assertFalse(matches_sha256(path, digest))


if __name__ == "__main__":
    unittest.main()
