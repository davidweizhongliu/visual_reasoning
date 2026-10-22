"""Safe, hash-matched staging for throwaway evaluation workdirs."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from sam3_stage import Sam3ResultIndex, file_sha256


class Sam3StageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.results = self.root / "results"
        self.results.mkdir()
        self.video = self.root / "clip.mp4"
        self.video.write_bytes(b"video bytes")

    def test_hash_empty_small_and_multichunk_files(self):
        for payload in [b"", b"abc", bytes(range(256)) * 9000]:
            with self.subTest(size=len(payload)):
                self.video.write_bytes(payload)
                self.assertEqual(file_sha256(self.video), hashlib.sha256(payload).hexdigest())

    def result(self, name, digest=None, status="complete"):
        root = self.results / name
        (root / "frames").mkdir(parents=True)
        (root / "frames/000000.json").write_text("{}")
        (root / "manifest.json").write_text(json.dumps({
            "status": status, "source_sha256": digest or file_sha256(self.video)}))
        return root

    def test_only_complete_hash_matches_are_staged_with_relative_paths(self):
        matched = self.result("ball")
        self.result("other", "0" * 64)
        self.result("running", status="running")
        work = self.root / "work"
        work.mkdir()
        index = Sam3ResultIndex(self.results)
        staged = index.stage(self.video, work)
        self.assertEqual(staged, ["sam3_results/ball"])
        copied = work / staged[0] / "frames/000000.json"
        self.assertEqual(copied.read_text(), "{}")
        self.assertNotEqual(os.stat(copied).st_ino,
                            os.stat(matched / "frames/000000.json").st_ino)
        copied.write_text("changed in workdir")
        self.assertEqual((matched / "frames/000000.json").read_text(), "{}")

    def test_wrong_video_gets_no_results(self):
        self.result("ball")
        other = self.root / "other.mp4"
        other.write_bytes(b"different")
        work = self.root / "work"
        work.mkdir()
        self.assertEqual(Sam3ResultIndex(self.results).stage(other, work), [])
        self.assertFalse((work / "sam3_results").exists())

    def test_symlinks_and_malformed_manifests_are_skipped(self):
        unsafe = self.result("unsafe")
        (unsafe / "leak").symlink_to(self.video)
        broken = self.results / "broken"
        broken.mkdir()
        (broken / "manifest.json").write_text("not json")
        index = Sam3ResultIndex(self.results)
        self.assertFalse(index.by_hash)
        self.assertEqual(len(index.skipped), 2)


if __name__ == "__main__":
    unittest.main()
