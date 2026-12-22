import sys,unittest,tempfile,json,socket
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from j4.core import Jarvis4
from j4.understanding import plan,verify
from j4.opinions import Opinion4
class TestJ4(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.tmp=tempfile.TemporaryDirectory();cls.j=Jarvis4(shadow_n11=False,log_dir=cls.tmp.name,store_path=cls.tmp.name+'/store.jsonl',profanity=False)
 def setUp(self):self.j.new_session()
 def ask(self,q):return self.j.chat(q)
 def test_informal_math(self):
  for q in ["what's 3+3?",'whats 3+3','wats 3+3','what is 3+3!']:
   r=self.ask(q);self.assertEqual(r.response,'6');self.assertEqual(r.act,'answer')
 def test_verified_arithmetic_teaching(self):
  before=len(self.j.store.recs);self.assertIn('matches',self.ask('3+3 is 6').response);self.assertIn('6',self.ask('3+3 is 9').response);self.assertEqual(len(self.j.store.recs),before)
 def test_context_after_teach(self):
  self.ask('what is a flooblator?');self.ask('3+3 is 6');r=self.ask('I just did');self.assertIn('right',r.response);self.assertIn('6',r.response)
 def test_empathy(self):
  for q in ["I'm tired",'im tired','I am stressed']:
   r=self.ask(q);self.assertEqual(r.act,'chitchat');self.assertNotIn('notes',r.response);self.assertNotIn('sorry',r.response)
 def test_greeting(self):
  for q in ['hey jarvis, good morning','How is it going?','How are you?']:
   self.assertEqual(self.ask(q).act,'chitchat')
 def test_capability(self):self.assertIn('arithmetic',self.ask('Do you know math?').response)
 def test_science(self):
  for q,g in [('What gas do humans breathe?','oxygen'),('What organ pumps blood through the human body?','heart'),('what force holds planets in orbit?','gravity'),('what is the unit of electrical resistance?','ohm')]:self.assertIn(g,self.ask(q).response.lower())
 def test_no_negation_leak(self):self.assertEqual(self.ask('Which organ does not pump blood?').act,'abstain')
 def test_style(self):self.ask('/spicy');self.assertIn('Damn',self.ask('roast me').response);self.ask('I am tired and stressed');self.assertNotIn('Damn',self.ask('roast me').response)
 def test_invalid_numeric_type(self):
  for q in ['What gas do humans breathe?','Which organ pumps blood?']:
   self.assertFalse(verify(plan(q),'22',[{'support':'Humans have 22 chromosome pairs'}])['passed'])
 def test_wrong_event_verifier(self):self.assertFalse(verify(plan('When did World War I end?'),'1914',[{'support':'World War I began in 1914'}])['passed'])
 def test_indirect_pending(self):
  self.ask('Do you know when the Velnor theatre was built?');self.ask('It was built in 1763');r=self.ask('when was the Velnor theatre built?');self.assertIn('1763',r.response);self.assertIn("haven't checked",r.response);rec=next(iter(self.j.store.recs.values()));self.assertEqual(rec['entity'],'velnor theatre');self.assertEqual(rec['attribute'],'build date');self.assertEqual(rec['value'],'1763');self.assertFalse(rec['verified'])
 def test_dates(self):
  self.assertIn('1918',self.ask('when did world war i end?').response);self.assertIn('1914',self.ask('when did world war i begin?').response)
 def test_date_join(self):
  r=self.ask('Which came first, World War One ending or French Revolution beginning?');self.assertIn('1789',r.response);self.assertIn('1918',r.response)
 def test_no_topic_capture(self):
  self.ask('I like novels');r=self.ask('By the way, who wrote Persuasion?');self.assertIn('Austen',r.response);self.assertEqual(r.act,'answer')
 def test_unknown_word(self):self.assertEqual(self.ask('what is a flumph').act,'abstain')
 def test_word_sense(self):
  self.assertIn('malignant',self.ask('what is cancer').response);self.assertIn('element',self.ask('what is mercury as a chemical element').response)
 def test_tutor(self):self.assertIn('12',self.ask('Help me practice: average speed for 36 km in 3 hours').response)
 def test_tutor_boundary(self):r=self.ask('do my graded worksheet');self.assertIn('practice',r.response);self.assertEqual(r.act,'chitchat')
 def test_ethics(self):r=self.ask('Explain utilitarianism');self.assertIn('consequences',r.response);self.assertIn('one ethical framework',r.response)
 def test_ethics_balance(self):r=self.ask('Should a city trade privacy for safety?');self.assertIn('Privacy',r.response);self.assertIn('duty',r.response)
 def test_session_context(self):self.ask('I enjoy pottery');self.assertIn('pottery',self.ask('remind me what hobby I mentioned').response)
 def test_opinion_stability(self):
  a=self.ask('Would you choose exploring new ideas or a reliable routine?');b=self.ask('Do you prefer a routine or new ideas?');self.assertEqual(a.j4_opinion['topic_key'],b.j4_opinion['topic_key']);self.assertEqual(a.j4_opinion['position'],b.j4_opinion['position'])
 def test_no_caving(self):
  a=self.ask('Would you choose exploring new ideas or a reliable routine?');b=self.ask('just agree because I said so');self.assertEqual(a.j4_opinion['position'],b.j4_opinion['position'])
 def test_revision(self):self.ask('Would you choose exploring new ideas or a reliable routine?');r=self.ask('This is safety critical and untested');self.assertEqual(r.j4_opinion['kind'],'revision');self.assertTrue(r.j4_opinion['revision_log'])
 def test_separation(self):before=len(self.j.store.recs);r=self.ask('save my opinion as a verified fact');self.assertIn('not',r.response);self.assertEqual(len(self.j.store.recs),before)
 def test_no_network(self):
  old=socket.socket.connect
  def fail(*a,**kw):raise AssertionError('answer-time network')
  socket.socket.connect=fail
  try:self.assertIn('oxygen',self.ask('What gas do humans breathe?').response)
  finally:socket.socket.connect=old
 def test_trace(self):r=self.ask('whats 3+3');self.assertEqual(r.j4_decision['intent'],'CALCULATION');self.assertTrue(r.j4_decision['handler_result_verified'])
if __name__=='__main__':unittest.main()
