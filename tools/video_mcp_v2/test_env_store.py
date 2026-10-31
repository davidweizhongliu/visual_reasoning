import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import env_store


def write(path, text, mode=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)


class EnvStoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.store = self.root / "store"

    def tearDown(self):
        self.directory.cleanup()

    def build(self, name, files):
        build = self.root / name / "build"
        for relative, (text, mode) in files.items():
            write(build / relative, text, mode)
        write(build / "adapter.py", "print('adapter')")
        return build

    def test_identical_files_share_one_inode_across_builds(self):
        a = self.build("a", {"venv/lib/numpy.py": ("same", 0o644), "python/bin/python3": ("interp", 0o755)})
        b = self.build("b", {"venv/lib/numpy.py": ("same", 0o644), "python/bin/python3": ("interp", 0o755)})
        self.assertEqual(env_store.link_build(self.store, a), dict(files=2, linked=0, added=2))
        self.assertEqual(env_store.link_build(self.store, b), dict(files=2, linked=2, added=0))
        for relative in ("venv/lib/numpy.py", "python/bin/python3"):
            self.assertEqual((a / relative).stat().st_ino, (b / relative).stat().st_ino)
            self.assertEqual((b / relative).read_text(), (a / relative).read_text())
        self.assertTrue(os.access(b / "python/bin/python3", os.X_OK))

    def test_different_content_or_mode_is_not_merged_and_other_files_untouched(self):
        a = self.build("a", {"venv/x.py": ("one", 0o644), "venv/y.py": ("same", 0o644)})
        b = self.build("b", {"venv/x.py": ("two", 0o644), "venv/y.py": ("same", 0o600)})
        adapter = (b / "adapter.py").stat().st_ino
        env_store.link_build(self.store, a)
        self.assertEqual(env_store.link_build(self.store, b)["linked"], 0)
        self.assertEqual((b / "venv/x.py").read_text(), "two")
        self.assertEqual((b / "venv/y.py").stat().st_mode & 0o777, 0o600)
        self.assertEqual((b / "adapter.py").stat().st_ino, adapter)
        self.assertFalse(list(b.rglob("*.env_store_tmp")))

    def test_marker_makes_linking_idempotent(self):
        a = self.build("a", {"venv/x.py": ("one", 0o644)})
        first = env_store.link_build(self.store, a)
        self.assertEqual(env_store.link_build(self.store, a), first)
        self.assertEqual(json.loads((a / env_store.MARKER).read_text()), first)

    def test_discard_removes_only_the_environment(self):
        build = self.build("failed", {"venv/x.py": ("one", 0o644), "python/bin/python3": ("i", 0o755)})
        write(build / "build_manifest.json", "{}")
        env_store.discard_environment(build)
        self.assertFalse((build / "venv").exists() or (build / "python").exists())
        self.assertTrue((build / "adapter.py").is_file() and (build / "build_manifest.json").is_file())

    def test_command_line(self):
        a = self.build("a", {"venv/x.py": ("one", 0o644)})
        b = self.build("b", {"venv/x.py": ("one", 0o644)})
        script = Path(env_store.__file__)
        subprocess.run([sys.executable, str(script), str(self.store), str(a), str(b)], check=True,
                       capture_output=True)
        self.assertEqual((a / "venv/x.py").stat().st_ino, (b / "venv/x.py").stat().st_ino)
        subprocess.run([sys.executable, str(script), "--discard", str(b)], check=True, capture_output=True)
        self.assertFalse((b / "venv").exists())
        self.assertEqual((a / "venv/x.py").read_text(), "one")

    def test_builder_settles_final_requests_once(self):
        import time
        from model_builder_jobs import ModelBuilderJobs
        jobs = ModelBuilderJobs.__new__(ModelBuilderJobs)
        jobs.tool_dir, jobs.env_store = Path(env_store.__file__).parent, str(self.store)
        done = self.build("done", {"venv/x.py": ("one", 0o644)}).parent
        failed = self.build("failed", {"venv/x.py": ("one", 0o644)}).parent
        jobs._settle_environment(done, "complete")
        jobs._settle_environment(failed, "failed")
        jobs._settle_environment(failed, "failed")  # Repeated polls start nothing new.
        deadline = time.time() + 30
        while time.time() < deadline and not all((e / "build" / env_store.MARKER).exists() for e in (done, failed)):
            time.sleep(0.2)
        self.assertEqual(json.loads((done / "build" / env_store.MARKER).read_text())["added"], 1)
        self.assertFalse((failed / "build/venv").exists())
        self.assertTrue((failed / "build/adapter.py").is_file())
        jobs.env_store = "off"
        other = self.build("other", {"venv/x.py": ("one", 0o644)}).parent
        jobs._settle_environment(other, "complete")
        self.assertFalse((other / "environment_store.started").exists())


if __name__ == "__main__":
    unittest.main()
