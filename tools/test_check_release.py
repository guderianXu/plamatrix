"""Local repository fixtures for check_release.py."""

from pathlib import Path
import subprocess
import tempfile
import unittest

from check_release import compare, git


class ReleaseComparison(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "source"
        self.collection = Path(directory.name) / "collection"
        for root in (self.source, self.collection):
            root.mkdir()
            git(root, "init", "--quiet")
            git(root, "config", "user.name", "Fixture")
            git(root, "config", "user.email", "fixture@example.invalid")
        self.nested = self.collection / "plamatrix"
        self.nested.mkdir()
        for folder in (self.source, self.nested):
            (folder / "CMakeLists.txt").write_text("project(sample)\n", encoding="utf-8")
        (self.collection / "other").write_text("other", encoding="utf-8")
        self.commit(self.source)
        self.commit(self.collection)

    @staticmethod
    def commit(root):
        git(root, "add", ".")
        git(root, "-c", "commit.gpgSign=false", "commit", "--quiet", "-m", "Fixture")

    def test_same_files_then_omitted_operator(self):
        self.assertTrue(compare(self.source, self.collection)["trees_match"])
        (self.source / "op.cpp").write_text("int op();", encoding="utf-8")
        report = compare(self.source, self.collection)
        self.assertTrue(report["plamatrix"]["dirty"])
        self.assertTrue(report["trees_match"])
        self.commit(self.source)
        self.assertFalse(compare(self.source, self.collection)["trees_match"])
        self.assertTrue(compare(self.source, self.collection, "HEAD~1")["trees_match"])

    def test_only_subtree_matters(self):
        (self.collection / "other").write_text("edited", encoding="utf-8")
        self.assertFalse(compare(self.source, self.collection)["plalibs"]["dirty"])
        (self.nested / "extra").write_text("edited", encoding="utf-8")
        self.assertTrue(compare(self.source, self.collection)["plalibs"]["dirty"])
        self.commit(self.collection)
        self.assertFalse(compare(self.source, self.collection)["trees_match"])

    def test_reject_missing_or_invalid_subtree(self):
        with self.assertRaises(subprocess.CalledProcessError):
            compare(self.source, self.source)
        with self.assertRaises(ValueError):
            compare(self.nested, self.collection)


if __name__ == "__main__":
    unittest.main()
