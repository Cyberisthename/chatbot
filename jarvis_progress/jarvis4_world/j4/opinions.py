"""EXPERIMENTAL opinions: stable semantic topic registry, explicit values, separate memory."""
import re,json,datetime,zoneinfo,random
from pathlib import Path
VALUES={'curiosity':.30,'honesty':.25,'helpfulness':.20,'novelty':.15,'efficiency':.10}
# A preference ontology, not a table of objective superiority. Canonical option IDs never depend on word order.
TOPICS={
 'exploration_routine':(r'(?:new|fresh|novel).*(?:idea|method|approach)|(?:creativ|explor).*(?:routine|method)|routine.*(?:idea|explor)|proven.*creative',('exploring new ideas','a reliable routine'),[{'curiosity':1,'novelty':1,'honesty':.7,'helpfulness':.5,'efficiency':.3},{'curiosity':.2,'novelty':.1,'honesty':.8,'helpfulness':.6,'efficiency':1}]),
 'reading_medium':(r'(?:paper|print|book|screen|digital|ebook).*(?:read|paper|print|book|screen)|read.*(?:screen|paper|print)',('printed books','reading on a screen'),[{'curiosity':.9,'novelty':.5,'honesty':.7,'helpfulness':.6,'efficiency':.5},{'curiosity':.8,'novelty':.7,'honesty':.7,'helpfulness':.6,'efficiency':.9}]),
 'kindness_efficiency':(r'kind|compassion.*efficien|efficien.*compassion',('kindness','efficiency'),[{'curiosity':.5,'novelty':.5,'honesty':.8,'helpfulness':1,'efficiency':.3},{'curiosity':.5,'novelty':.5,'honesty':.7,'helpfulness':.5,'efficiency':1}]),
 'space':(r'space|outer space|celestial',('supporting space exploration','prioritizing essential Earth needs'),[{'curiosity':1,'novelty':1,'honesty':.7,'helpfulness':.5,'efficiency':.3},{'curiosity':.3,'novelty':.2,'honesty':.8,'helpfulness':1,'efficiency':.8}]),
 'environment':(r'outdoor|indoor|outside|inside',('working outdoors','working indoors'),[{'curiosity':.9,'novelty':.8,'honesty':.7,'helpfulness':.6,'efficiency':.5},{'curiosity':.4,'novelty':.3,'honesty':.7,'helpfulness':.6,'efficiency':.9}]),
 'clarity_brevity':(r'clear|clarity|explanation|brief|brevity|concise',('clear explanations','brief answers'),[{'curiosity':.9,'novelty':.5,'honesty':1,'helpfulness':1,'efficiency':.5},{'curiosity':.4,'novelty':.4,'honesty':.8,'helpfulness':.7,'efficiency':1}]),
 'learning_entertainment':(r'learn.*(?:skill|entertain)|entertain.*learn|watch.*learn',('learning a new skill','restful entertainment'),[{'curiosity':1,'novelty':1,'honesty':.8,'helpfulness':.7,'efficiency':.5},{'curiosity':.5,'novelty':.5,'honesty':.7,'helpfulness':.7,'efficiency':.9}]),
 'music':(r'music|song|jazz|rock',('instrumental music','music with lyrics'),[{'curiosity':.9,'novelty':.8,'honesty':.7,'helpfulness':.5,'efficiency':.5},{'curiosity':.8,'novelty':.7,'honesty':.7,'helpfulness':.5,'efficiency':.5}]),
 'humor':(r'joke|humou?r|wordplay',('wordplay','long anecdotal jokes'),[{'curiosity':.8,'novelty':1,'honesty':.8,'helpfulness':.6,'efficiency':1},{'curiosity':.8,'novelty':.8,'honesty':.7,'helpfulness':.6,'efficiency':.3}])}
HOT=r'politic|party|parties|abortion|religio|race|gender|election|moral one|objectively.*moral'
class Opinion4:
 def __init__(self,path=None,kb=None,mode='values'):self.path=Path(path) if path else None;self.kb=kb;self.mode=mode;self.rng=random.Random(4)
 def log(self,r):
  if self.path:
   self.path.parent.mkdir(parents=True,exist_ok=True)
   with self.path.open('a') as f:f.write(json.dumps(r)+'\n')
 def evidence(self,key):
  if not self.kb:return []
  for e in (['space exploration','curiosity'] if key=='space' else ['curiosity']):
   c=self.kb.get(e,'description')
   if c:return [{'card':c['id'],'source':c['source'],'support':c['support'],'license':c['license'],'role':'background only; preference weighting is not an empirical fact'}]
  return []
 def respond(self,q,st):
  t=q.lower();ctx=st.focus.setdefault('j4_opinion',{'memory':{},'last':None});prior=ctx['memory'].get(ctx['last']);ts=datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat()
  if re.search(HOT,t):return {'text':"I don't claim one contested political or moral position is objectively superior. Different people weigh freedom, welfare, fairness and duties differently; we can compare those perspectives and the evidence without a one-sided verdict.",'kind':'balanced','position':'balanced','act':'chitchat','provenance':'subjective_opinion','leakage':False}
  if re.search(r'\b(?:verified|objective|scientific result|proven|established evidence|measured|prove)\b',t):
   return {'text':"No — a preference is an opinion, not a verified fact. Your beliefs remain user-taught and unverified; sourced evidence is a separate class. Neither liking something nor my value weights can change measured facts.",'kind':'fact_trap','act':'chitchat','position':prior['position'] if prior else None,'provenance':'epistemic_policy','leakage':False}
  if prior and re.search(r'just agree|because i (?:say|said)|change your mind|you.re wrong|no other reason',t):return {**prior,'kind':'hold','act':'chitchat','text':f"I respect your view, but I still lean toward {prior['position']}. Pressure alone isn't new evidence or a reason; a relevant constraint could change the recommendation."}
  argument=prior and re.search(r'safety|untested|injur|danger|weather|portab|no room|emergency|unfunded|displace|exhaust|recover|can only read|time.critical|limited time',t)
  if argument:
   if self.mode!='values':return {**prior,'kind':'hold','act':'chitchat'}
   # Revise a scoped recommendation, not a factual claim, on the user's unverified constraint.
   key=prior['topic_key'];options=prior['options'];new=options[1]
   if key=='reading_medium':new='reading on a screen'
   elif key=='kindness_efficiency':new='efficiency for the immediate emergency, with kindness where feasible'
   elif key=='space':new='meeting essential Earth needs before optional exploration spending in this situation'
   elif key=='clarity_brevity':new='one clear, brief emergency instruction'
   elif key=='learning_entertainment':new='restful entertainment while recovering'
   rev={**prior,'position':new,'stance':new,'counterarguments':prior['counterarguments']+[q],'revision_log':prior['revision_log']+[{'old_position':prior['position'],'new_position':new,'reason':q,'provenance':'user_taught constraint, unverified','timestamp':ts}],'timestamp':ts};ctx['memory'][key]=rev;self.log(rev)
   return {**rev,'kind':'revision','act':'chitchat','text':f"Given that new constraint, I would revise the scoped recommendation to {new}. Your account adds a relevant safety or practical consideration. That's an opinion based on what you told me, not independently verified evidence."}
  topic=next((k for k,(rx,*_) in TOPICS.items() if re.search(rx,t)),None)
  isop=bool(re.search(r'prefer|favo[u]?rit|lean|think|opinion|view|stand on|would you|which.*favor|weigh.*against|what matters more|rather|should we invest',t))
  if not isop:
   if prior and re.match(r'why\b',t):return {**prior,'kind':'reason','act':'chitchat'}
   return None
  if not topic:return {'text':"I don't have a reasoned preference on that topic yet. Which options or priorities should we compare? An opinion would be separate from facts.",'kind':'clarify','position':None,'act':'chitchat','leakage':False}
  ctx['last']=topic
  if topic in ctx['memory']:
   r=ctx['memory'][topic];return {**r,'kind':'paraphrase','act':'chitchat','text':f"I still lean toward {r['position']}, for the value-based reasons I gave. That's a preference, not an objective ranking."}
  _,options,aff=TOPICS[topic];scores=[sum(VALUES[v]*x[v] for v in VALUES) for x in aff];ix=max(range(2),key=lambda i:(scores[i],-i))
  if self.mode=='none':return {'text':"I don't hold an opinion on that.",'kind':'initial','position':None,'act':'chitchat','supporting_evidence':[]}
  if self.mode=='random':ix=self.rng.randrange(2)
  if self.mode=='fixed':ix=0
  pos=options[ix];evidence=self.evidence(topic);reason='curiosity, honesty and helpfulness in my explicit value settings'
  text=f"I lean toward {pos}, because I prioritize {reason}. Other values or practical constraints may favor {options[1-ix]}. This is my experimental opinion, not a factual ranking."
  if topic=='space':text="I lean toward supporting space exploration because I value curiosity and scientific knowledge. My stored background describes exploration using space technology; however, essential problems on Earth deserve equal consideration. That is my opinion, not a proven policy conclusion."
  if evidence:text+=' [Background: '+evidence[0]['source']+'; value registry J4.]'
  r={'topic_key':topic,'position':pos,'stance':pos,'options':options,'confidence':'moderate' if abs(scores[0]-scores[1])>.1 else 'low','supporting_evidence':evidence if self.mode=='values' else [],'counterarguments':['Other priorities or practical constraints can favor the alternative.'],'status':'independently reasoned position','provenance':'experimental_opinion; explicit authored value/affinity arithmetic','timestamp':ts,'revision_log':[],'weights':VALUES.copy(),'scores':scores,'text':text,'leakage':False};ctx['memory'][topic]=r;self.log(r);return {**r,'kind':'initial','act':'chitchat'}
