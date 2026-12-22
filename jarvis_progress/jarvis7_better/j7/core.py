from pathlib import Path
from j5.core import Jarvis5
from .opinions import Opinions7
from .library import StrictLibrary
from .casual import Casual7
class Jarvis7(Jarvis5):
 def attach7(self,stage,root):
  self.stage7=stage;self.root7=Path(root);self.op7=Opinions7(self.root7/'store',self.kb) if stage==1 else None
  self.lib7=StrictLibrary() if stage==2 else None
  self.casual7=Casual7() if stage==3 else None
  self.diag['j7']={'stage':stage,'opinions':stage==1,'library':stage==2,'casual':stage==3,'no_external_model':True}
 def _dispatch(self,turn):
  if self.stage7==3:
   r=self.casual7.respond(turn.user_raw,self.state,self)
   if r:
    if 'delegate'in r:return self.delegate(turn,r['delegate'])
    if r.get('support'):
     self._verified=True;self._j5['selected_act']=r['semantic'];self._j5['epistemic_class']='user_taught'
     return self._emit(turn,r['text'],'answer','j7:session_recall',[{'module':'J7.session','provenance':'user_taught','verified':False,'support':r['support']}],r['support'])
    return self.say(turn,r['text'],r.get('act','chitchat'),r['semantic'],r.get('expected'))
  if self.stage7==1 and not turn.user_raw.startswith('/'):
   op=self.op7.respond(turn.user_raw,self.state)
   if op:
    self._j5['selected_act']='OPINION' if op['record'] else 'EPISTEMIC_POLICY';self._j5['epistemic_class']='opinion' if op['record'] else 'user_taught' if op['kind'].startswith('belief') else 'epistemic_policy'
    turn.j7_opinion=op;self.state.focus['j3_class']=self._j5['epistemic_class']
    return self._emit(turn,op['text'],'chitchat','j7:opinion',[{'module':'J7.opinion','provenance':self._j5['epistemic_class'],'record':op['record'],'kind':op['kind'],'verified':False}])
  if self.stage7==2 and self._plan['intent'] not in ['CALCULATION','TEACHING_CALCULATION','TEACHING_CORRECTION','TUTOR_BOUNDARY','CAPABILITY']:
   request=self.lib7.request(self._plan['query'])
   if request:
    if self._typed_recall(turn):return
    c=self.lib7.candidate(request);v=self.lib7.verify(request,c) if c else {'passed':False,'reasons':self.lib7.audit}
    turn.j7_library={'request':request,'verification':v,'candidate':c['id'] if c else None}
    if c and v['passed']:
     self._verified=True;self._plan.update(target_slot=request['slot'],expected_type=c['actual_type']);self._plan['verification'].append(v)
     self.state.focus.pop('n12_pending_q',None);self.state.focus['j3_entity']=c['subject'];self.state.focus['j3_class']='fact'
     prov=[{'module':'J7.strict_library','provenance':'sourced','verified':False,**{k:c.get(k)for k in ['id','source','support','license','snapshot','actual_type','relation','extraction']}}]
     return self._emit(turn,'The evidence says: '+str(c['value']).rstrip('.')+'. [Source: '+c['source']+'; '+c['license']+']','answer','j7:strict_library',prov,str(c['value']))
    if request['slot'] in ['currency','language'] or request['mixed']:
     return self._gap(turn)
    # Definitions without an explicit glossary proof are not BM25-backed facts.
    # Preserve frozen core when no glossary candidate exists; never activate old loose library.
  return super()._dispatch(turn)
