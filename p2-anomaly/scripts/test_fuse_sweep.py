"""Regression check: a legacy 1-shot dump must never stand in for another cell."""

import tempfile
import unittest
from pathlib import Path

from fuse_sweep import find_dump


class DumpSelectionTest(unittest.TestCase):
    def test_legacy_dump_only_matches_one_shot_seed_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            legacy = Path(tmp) / "e1_dino448_nomask.json"
            legacy.touch()
            self.assertEqual(find_dump(tmp, "dinov2", 1, 0), str(legacy))
            self.assertIsNone(find_dump(tmp, "dinov2", 8, 0))
            self.assertIsNone(find_dump(tmp, "dinov2", 1, 1))


if __name__ == "__main__":
    unittest.main()
