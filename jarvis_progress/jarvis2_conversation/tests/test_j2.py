import os, sys, tempfile, unittest
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jarvis2.core import Jarvis2
TMP = tempfile.mktemp(suffix=".jsonl")
J = Jarvis2(shadow_n11=True, learned_path=TMP)

class T(unittest.TestCase):
    def test_learn_persist_new_instance(self):
        J.new_session(); J.chat("remember that the river of grelm is the oskar")
        J2 = Jarvis2(shadow_n11=False, learned_path=TMP)
        t = J2.chat("what is the river of grelm")
        self.assertIn("You told me", t.response); self.assertIn("oskar", t.response.lower())
    def test_hedge_not_saved(self):
        J.new_session(); n = len(J.learned.recs); J.chat("who painted the zorp mural"); J.chat("maybe it was kim")
        self.assertEqual(len(J.learned.recs), n)
    def test_reversed_capital(self):
        J.new_session(); t = J.chat("what is the capital of quendara"); self.assertEqual(t.act, "abstain")
    def test_n11_crash_does_not_break(self):
        J.new_session(); orig = J.n11.interpret
        J.n11.interpret = lambda *a: (_ for _ in ()).throw(RuntimeError("boom"))
        try:
            t = J.chat("who wrote dracula")
        finally:
            J.n11.interpret = orig
        self.assertIn("Stoker", t.response)
    def test_history_card_has_source(self):
        J.new_session(); t = J.chat("in what year did the ottomans take constantinople")
        self.assertIn("1453", t.response); self.assertIn("Wells", t.response)
    def test_n11_never_decides(self):
        J.new_session(); t = J.chat("who wrote hamlet"); self.assertFalse(t.shadow_n11.get("used_for_decision", False))

if __name__ == "__main__":
    unittest.main()
