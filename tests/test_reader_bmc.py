import unittest

from verification.reader_bmc import FRAMES, verify


class ReaderProofLog(unittest.TestCase):
    def test_requires_every_frame_and_final_result(self):
        rows = [f"  {i} + : Var = 42\n" for i in range(FRAMES)]
        summary = f"No output asserted in {FRAMES} frames."
        full = "".join(rows)
        verify(full + summary)
        for log in (full, full + "Output 0 asserted", "".join(rows[:-1]) + summary,
                    full + rows[-1] + summary, "".join(reversed(rows)) + summary):
            with self.subTest(log=log), self.assertRaises(ValueError):
                verify(log)
