from pathlib import Path
from j5.core import Jarvis5
from .opinions import Opinions7
class Jarvis7(Jarvis5):
 def attach7(self,stage,root):
  self.stage7=stage;self.root7=Path(root);self.op7=Opinions7(self.root7/'store',self.kb) if stage>=1 else None
  self.diag['j7']={'stage':stage,'opinions':stage>=1,'library':False,'casual':False,'no_external_model':True}
 def _dispatch(self,turn):
  if self.stage7>=1 and not turn.user_raw.startswith('/'):
   op=self.op7.respond(turn.user_raw,self.state)
   if op:
    self._j5['selected_act']='OPINION' if op['record'] else 'EPISTEMIC_POLICY';self._j5['epistemic_class']='opinion' if op['record'] else 'user_taught' if op['kind'].startswith('belief') else 'epistemic_policy'
    turn.j7_opinion=op;self.state.focus['j3_class']=self._j5['epistemic_class']
    return self._emit(turn,op['text'],'chitchat','j7:opinion',[{'module':'J7.opinion','provenance':self._j5['epistemic_class'],'record':op['record'],'kind':op['kind'],'verified':False}])
  return super()._dispatch(turn)
