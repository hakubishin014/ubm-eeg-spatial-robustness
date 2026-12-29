"""Unit tests for P3-2 transfer stabilization (0 CU, no GPU)."""

from __future__ import annotations

import hashlib
import random
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import p3_2_run_l4 as p3_2  # noqa: E402


class TestP32TransferStabilization(unittest.TestCase):
    def test_default_part_size_is_within_4_to_8_mb(self) -> None:
        self.assertEqual(p3_2.TRANSFER_PART_BYTES, 6 * 1024 * 1024)
        self.assertGreaterEqual(p3_2.TRANSFER_PART_BYTES, 4 * 1024 * 1024)
        self.assertLessEqual(p3_2.TRANSFER_PART_BYTES, 8 * 1024 * 1024)

    def test_build_s3_url(self) -> None:
        self.assertEqual(
            p3_2.build_s3_url("sub-001", 4),
            "https://s3.amazonaws.com/openneuro.org/ds004362/sub-001/eeg/sub-001_task-motion_run-4_eeg.set",
        )

    def test_compute_backoff_delay_is_jittered_and_bounded(self) -> None:
        rng1 = random.Random(1)
        rng2 = random.Random(2)
        d1 = p3_2.compute_backoff_delay(1, base_delay=2.0, cap=30.0, rng=rng1)
        d2 = p3_2.compute_backoff_delay(1, base_delay=2.0, cap=30.0, rng=rng2)
        self.assertGreaterEqual(d1, 1.0)
        self.assertLessEqual(d1, 3.0)
        self.assertNotEqual(d1, d2)
        d_high = p3_2.compute_backoff_delay(10, base_delay=2.0, cap=30.0, rng=random.Random(3))
        self.assertGreaterEqual(d_high, 15.0)
        self.assertLessEqual(d_high, 45.0)

    def test_build_parts_and_resume_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "sample.bin"
            payload = (b"0123456789abcdef" * 1024) + b"TAIL"
            src.write_bytes(payload)
            parts_dir = tmp / "parts"

            meta = p3_2.build_parts_from_file(src, parts_dir, prefix="p.part_", part_bytes=5000)
            self.assertEqual(meta["tar_sha256"], hashlib.sha256(payload).hexdigest())
            self.assertGreaterEqual(len(meta["part_names"]), 3)

            reassembled = b"".join((parts_dir / nm).read_bytes() for nm in meta["part_names"])
            self.assertEqual(reassembled, payload)

            # Simulate remote having part 0 exact, part 1 wrong SHA, part 2 missing
            p0, p1, p2 = meta["part_names"][:3]
            remote_inv = {
                p0: {"size": meta["part_sizes"][p0], "sha256": meta["part_sha256s"][p0]},
                p1: {"size": meta["part_sizes"][p1], "sha256": "deadbeef"},
            }
            skipped, pending = p3_2.compute_upload_resume_skip(meta, remote_inv)
            self.assertEqual(skipped, [p0])
            self.assertIn(p1, pending)
            self.assertIn(p2, pending)

    def test_direct_and_upload_remote_scripts_compile(self) -> None:
        compile(p3_2.REMOTE_DIRECT_INGEST_SCRIPT, "REMOTE_DIRECT_INGEST_SCRIPT", "exec")
        compile(p3_2.REMOTE_INVENTORY_SCRIPT, "REMOTE_INVENTORY_SCRIPT", "exec")
        compile(p3_2.REMOTE_SETUP_SCRIPT, "REMOTE_SETUP_SCRIPT", "exec")
        compile(p3_2.REMOTE_RUN_CHUNK_SCRIPT, "REMOTE_RUN_CHUNK_SCRIPT", "exec")

    def test_build_p3_2_chunks_still_50_passes(self) -> None:
        chunks = p3_2.build_p3_2_chunks(PROJECT_ROOT / p3_2.CHANNEL_SETS_MANIFEST)
        self.assertEqual(sum(len(v) for v in chunks.values()), 50)


if __name__ == "__main__":
    unittest.main()
