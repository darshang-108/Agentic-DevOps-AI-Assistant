"""Check the launcher never replaces an existing or partial user index."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import start


class LauncherTests(unittest.TestCase):
    def test_index_creation_only_for_first_run(self):
        with tempfile.TemporaryDirectory() as temp:
            db = Path(temp) / "index.faiss"
            meta = Path(temp) / "index_metadata.json"
            with (
                patch("start.INDEX_FILE", db),
                patch("start.META_FILE", meta),
                patch("start.subprocess.run") as build,
            ):
                start._index()
                build.assert_called_once()
                db.touch()
                with self.assertRaises(SystemExit):
                    start._index()
                meta.touch()
                start._index()
                build.assert_called_once()
