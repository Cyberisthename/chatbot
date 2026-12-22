"""Isolated J4 library hookup; base engine remains frozen."""
import sys,re,json,datetime
from pathlib import Path
H=Path(__file__).resolve().parent.parent;J=H.parent;sys.path.insert(0,str(J))
from j4.core import Jarvis4
from .retrieval import PassageLibrary,contract
class Jarvis4Library(Jarvis4):
 def __init__(self,*args,mode='strict',**kwargs):
  kwargs.update(library=False,opinions_enabled=False);super().__init__(*args,**kwargs);self.hook=PassageLibrary(mode);self.mode=mode;self.prefixes=json.loads((J/'knowledge/permissive_dialogue_bank.json').read_text());self.diag['j4']['variant']='library-hookup-'+mode;self.diag['library_hookup']={'mode':mode,'retrieval':'offline FTS5 BM25 + title boost + typed slots + relation extraction','library_answers_verified':True,'no_answer_time_network':True,'opinions_enabled':False}
 def _library_answer(self,turn,c):
  v=self.hook.verify(self._plan,c);self._plan['verification'].append({'candidate':c['id'],**v})
  if not v['passed']:return False
  self._verified=True;self.state.focus['j3_entity']=c['subject'];self.state.focus['j3_class']='fact';self.state.focus.pop('n12_pending_q',None)
  prov=[{'module':'J4.library_hookup','card':c['id'],'source':c['source'],'license':c['license'],'snapshot':c.get('snapshot'),'support':c['support'],'provenance':'sourced','verified':False,'extraction':c.get('extraction'),'relation':c['relation'],'type':c.get('actual_type'),'mode':self.mode}]
  value=str(c['value']);body='My offline source says: '+value.rstrip('.')+'. [Source: '+c['source']+'; '+c['license']+']';self._emit(turn,body,'answer','j4:library_hookup',prov,value);return True
 def _answer(self,turn,c,intent='j4:sourced'):
  # Core descriptions must not satisfy a newly explicit currency/language/why/function slot.
  slot=self._plan['target_slot']
  if slot in ['currency','language','cause','function'] and c.get('attribute')!=slot:
   self._plan['verification'].append({'candidate':c.get('id'),'passed':False,'reasons':['core candidate has wrong requested relation slot']});return False
  return super()._answer(turn,c,intent)
 def _dispatch(self,turn):
  p=contract(self._plan);q=p['query'];fact=p['intent'] in ['FACT_QUESTION','TUTOR']
  if fact:
   # Unknown entities, private information, future claims and unsupported universal premises never get BM25 guesses.
   forbidden=re.search(r'\b(?:fictional|imaginary|nonexistent|invented|made.up|password|secretly|guaranteed)\b|\bunknown\b.*\bterm\b|\b(?:every|all) (?:illness|disease)s?\b',q,re.I)
   future=any(int(y)>datetime.date.today().year for y in re.findall(r'\b(?:20|21)\d{2}\b',q)) or bool(re.search(r'\bwill\b.*\b(?:begin|start|grade|win|happen)\b',q,re.I))
   if forbidden or future:self._plan['library_guard']='unknown/private/future/universal claim';return self._gap(turn)
   # User-taught assertions take precedence, remaining explicitly unverified claims.
   if self._typed_recall(turn):return
   if p['target_slot'] in ['currency','language','capital']:
    c=self.hook.candidate(p);self._plan['retrieval_rejections']=self.hook.audit
    if c and self._library_answer(turn,c):return
    if p['target_slot'] in ['currency','language']:return self._gap(turn)
   # Preserve core science, math, conversation, tutoring and sense handlers. Library supplies additional relations before generic fallbacks.
   if p['target_slot'] in ['description','author','composer','artist','function','cause'] or p['expected_type']=='date':
    c=self.hook.candidate(p);self._plan['retrieval_rejections']=self.hook.audit
    if c and self._library_answer(turn,c):return
  return super()._dispatch(turn)
 def _route(self,turn):
  super()._route(turn)
  # Legacy fallback cannot swallow a failed specific-slot verifier by returning a generic definition.
  if turn.act=='answer' and self._plan['target_slot'] in ['currency','language','cause','function'] and not any(x.get('module')=='J4.library_hookup' or x.get('provenance')=='user_taught' for x in turn.provenance or []):
   self._plan['rejected_response']=turn.response;self._plan['verification'].append({'passed':False,'reasons':['legacy response does not prove requested relation']});self._verified=False;self._gap(turn)
