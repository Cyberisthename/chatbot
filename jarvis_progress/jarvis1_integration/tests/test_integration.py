"""Integration + fault-injection tests (run: python3 -m unittest tests/test_integration.py)."""
import sys, os, unittest
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jarvis1.orchestrator import Jarvis

J = Jarvis(shadow_n11=True, log_dir="/tmp/jarvis1_test_logs")


def boom(*a, **k):
    raise RuntimeError("injected failure")


class T(unittest.TestCase):
    def setUp(self):
        J.new_session()

    def test_live_cooperation_multiturn(self):
        t1 = J.chat("yo who rote dracula lol")
        self.assertIn("Stoker", t1.response)
        mods = [c.module for c in t1.calls]
        self.assertIn("N8.callosum", mods); self.assertIn("N4.memory", mods); self.assertIn("N11.shadow", mods)
        t2 = J.chat("ok what about frankenstien")
        self.assertIn("Shelley", t2.response); self.assertTrue(t2.resolution_notes)
        t3 = J.chat("did the same person write both of those?")
        self.assertEqual(t3.status, "false"); self.assertIn("different", t3.response.lower())

    def test_n8_requests_missing_slot(self):
        t = J.chat("whats the difference between the hybrid and generation accuracy in chat_rag")
        n8 = next(c for c in t.calls if c.module == "N8.callosum")
        self.assertGreaterEqual(n8.response["evidence_packets"], 1)
        self.assertLess(n8.response["bytes_moved"], n8.response["bytes_if_dumped_B"] / 50)
        self.assertIn("0.6", t.response)

    def test_n8_failure_falls_back_to_n7(self):
        orig = J.n8.m.answer; J.n8.m.answer = boom
        try:
            t = J.chat("what is the capital of zorblax")
        finally:
            J.n8.m.answer = orig
        self.assertIn("Quendara", t.response)
        self.assertTrue(any(c.module == "N8.callosum" and not c.ok for c in t.calls))
        self.assertEqual(t.decided_by, "N7.hsr")

    def test_n8_and_n7_failure_fall_back_to_memory(self):
        o8, o7 = J.n8.m.answer, J.n7.ad.answer
        J.n8.m.answer = boom; J.n7.ad.answer = boom
        try:
            t = J.chat("who founded amberfall")
        finally:
            J.n8.m.answer, J.n7.ad.answer = o8, o7
        self.assertIn("Lysara", t.response)

    def test_n11_crash_does_not_break_chat(self):
        o = J.n11.run_a4; J.n11.run_a4 = boom
        try:
            t = J.chat("who wrote hamlet")
        finally:
            J.n11.run_a4 = o
        self.assertIn("Shakespeare", t.response)
        self.assertFalse(t.shadow_n11["ok"])

    def test_unknown_vs_conflict_vs_uncertain(self):
        self.assertEqual(J.chat("what was the shadow probe kappa").status, "conflict")
        self.assertEqual(J.chat("what was the shadow probe lambda").status, "uncertain")
        self.assertEqual(J.chat("who wrote the bible").status, "unknown")

    def test_n11_never_decides(self):
        t = J.chat("who wrote moby dick")
        self.assertFalse(t.shadow_n11.get("used_for_decision"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
