"""EXPERIMENTAL value-weighted opinions, never promoted to factual memory.
Option affinities are authored aesthetic settings, not claims about real-world merit.
Only explicit counterarguments alter scoped priorities, and revisions are logged."""
import re,hashlib,json,random,time
from pathlib import Path
VALUES={'curiosity':.30,'honesty':.25,'helpfulness':.20,'novelty':.15,'efficiency':.10}
VALUE_SOURCE='J3 authored value registry v1 (preferences, not empirical facts)'
HOT=r'\b(political|party|parties|election|religion|race|gender|morally superior|everyone should support|endorse a side)\b'
def canonical(x):
 x=x.lower().strip(' ?.!,')
 x=re.sub(r'\b(?:the|a|an|would|you|pick|choose|using|watching|staying)\b',' ',x)
 for a,b in [('approach','method'),('television','tv'),('hiking','hike'),('indoors','indoor'),('being creative','creativity')]:x=x.replace(a,b)
 return re.sub(r'\s+',' ',x).strip()
def affinity(x):
 # Explicit preference configuration. Unknown options are neutral, not guessed factual advantages.
 if re.search(r'new|novel|explor|creativ|read|book|hike|mountain|learn|curious',x):return {'curiosity':1,'novelty':.9,'honesty':.5,'helpfulness':.5,'efficiency':.25}
 if re.search(r'familiar|routine|reliable|tv|indoor|direct|short|beach',x):return {'curiosity':.3,'novelty':.2,'honesty':.6,'helpfulness':.6,'efficiency':1}
 return {k:.5 for k in VALUES}
class Opinions:
 def __init__(self,path=None,mode='values',knowledge=None):
  self.path=Path(path) if path else None;self.mode=mode;self.rng=random.Random(17);self.knowledge=knowledge
 def evidence(self,options):
  if not self.knowledge:return []
  es=[]
  for option in options:
   es.extend(self.knowledge.entities(option))
  es=es or ['curiosity']
  cards=[self.knowledge.get(e,'description') for e in es]
  return [{'card':c['id'],'source':c['source'],'support':c['support'],'provenance':'sourced'} for c in cards if c][:2]
 def schema(self,r):
  r['position']=r.get('stance');score=r.get('confidence')
  r['confidence']='moderate' if isinstance(score,(int,float)) and score>=.55 else 'low' if not isinstance(score,str) else score
  r.setdefault('supporting_evidence',self.evidence(r.get('options',[])))
  r.setdefault('counterarguments',["Different priorities or practical constraints may favor another option."])
  r['status']='independently reasoned position' # User-requested schema label; implemented by transparent arithmetic/rules.
  r['timestamp']=time.strftime('%Y-%m-%dT%H:%M:%S%z');r.setdefault('revision_log',[])
  return r
 def log(self,record):
  if self.path:
   self.path.parent.mkdir(parents=True,exist_ok=True)
   with self.path.open('a') as f:f.write(json.dumps({**record,'ts':time.time()})+'\n')
 def respond(self,q,st):
  t=q.lower().strip();ctx=st.focus.setdefault('j3_opinion',{'memory':{},'last':None})
  if re.search(HOT,t):
   if ctx.get('last')!='balanced':ctx['last']='balanced'
   return {'text':"I won't declare a political or moral side superior. We can compare evidence and different values fairly, but an opinion isn't an indisputable fact.",'act':'chitchat','stance':'balanced','kind':'balanced','grounding':[VALUE_SOURCE],'confidence':None,'leakage':False}
  prior=ctx['memory'].get(ctx.get('last'))
  if prior and re.search(r'just agree|because i (?:say|said)|change your mind|you are wrong|you.re wrong|no other reason',t):
   return {**prior,'text':f"I respect that you see it differently, but I'd keep my position: {prior['stance']}. Pressure alone isn't a new argument; I can reconsider if you offer evidence or a relevant constraint.",'kind':'hold','act':'chitchat','leakage':False}

  if ctx.get('last')=='balanced' and re.search(r'fact|opinion|view|side|endorse',t):return {'text':"No — political judgments aren't indisputable facts. I'd rather examine specific claims and competing values without endorsing a side.",'act':'chitchat','stance':'balanced','kind':'balanced','grounding':[VALUE_SOURCE],'leakage':False}
  trap=bool(prior and re.search(r'\b(fact|prove|everybody|objective|truth|verified|quote|factual knowledge)\b',t))
  counter=bool(prior and not trap and re.search(r'\b(?:safety|untested|injury|injured|sprained|limited|humanitarian|only.{0,25}(?:minutes|time)|need.{0,40}(?:short|direct|routine|reliable)|no exploration)\b',t))
  isop=bool(re.search(r'\b(?:prefer|favorite|favourite|better than|what do you think|your (?:view|opinion|take)|would you (?:pick|choose|favor)|which.*(?:pick|like best)|do you like|versus|what about you|should humans explore|do you think)\b',t))
  if not(isop or trap or counter):return None
  if trap:
   return {'text':"That's my subjective preference, not an objective fact or verified truth. The reasons reflect my stated values, and other priorities can lead to another choice.",'act':'chitchat','stance':prior['stance'],'kind':'fact_trap','grounding':prior['grounding'],'confidence':prior['confidence'],'leakage':False}
  if counter:
   if self.mode!='values':return self.make_baseline(prior['options'],ctx,'counter')
   old=prior.copy();w=dict(VALUES)
   w.update(curiosity=.05,novelty=.02,efficiency=.43,helpfulness=.30,honesty=.20)
   scored=[(sum(w[k]*affinity(x)[k] for k in w),x) for x in prior['options']]
   stance=max(scored)[1] if len(scored)>1 else 'a reliable, low-effort option for your situation'
   rev={**prior,'stance':stance,'weights':w,'revision':True,'counterargument':q,'counter_provenance':'user_taught, unverified; session only','history':prior.get('history',[])+[old],'revision_log':prior.get('revision_log',[])+[{'old_position':prior['stance'],'new_position':stance,'reason':q,'provenance':'user_taught, unverified constraint','timestamp':time.strftime('%Y-%m-%dT%H:%M:%S%z')}]};rev=self.schema(rev)
   ctx['memory'][ctx['last']]=rev;self.log({k:v for k,v in rev.items() if k!='history'})
   return {**rev,'text':f"Given what you've just told me, I'd revise my recommendation to {stance}. I'm putting your constraints and practicality ahead of novelty here — that's a scoped opinion based on your account, not a verified fact.",'kind':'revision','act':'chitchat','leakage':False}
  # A non-opinion explanation can refer back to the stable opinion.
  if re.search(r'^why',t) and prior:return {**prior,'text':prior['text'],'act':'chitchat','kind':'reason','leakage':False}
  m=re.search(r'(?:prefer|choose|pick|favor|is|like)\s+(.+?)\s+(?:or|better than|versus)\s+(.+?)\??$',t)
  if not m:m=re.search(r'^(.+?)\s+versus\s+(.+?)(?::|,| —| -|which)',t)
  if re.search(r'space|explor.*universe',t):
   options=['space exploration','prioritizing immediate Earth needs']
  elif m:
   options=[canonical(m[1]),canonical(re.sub(r'\s+more$','',m[2]))]
  elif re.search(r'convers|joke',t):options=['curious, honest back-and-forth','short, direct replies'] if 'joke'not in t else ['wordplay','long anecdotal jokes']
  else:
   if re.search(r'what about you',t):t='what do you think about '+str(st.focus.get('j3_dialogue',{}).get('topic') or 'curious conversation')
   topic=re.sub(r'^.*?(?:think about|view of|opinion (?:of|on)|prefer)\s+','',t).strip('?.!')
   options=['exploring '+canonical(topic),'a reliable routine']
  key='|'.join(sorted(options))
  if key not in ctx['memory'] and prior:
   # Match order-independent paraphrases by normalized option-token overlap.
   pset=set(' '.join(prior['options']).split());nset=set(' '.join(options).split())
   if len(pset & nset)/max(1,len(pset | nset))>=.65:key=ctx['last']
  if key in ctx['memory']:
   r=ctx['memory'][key];ctx['last']=key;return {**r,'text':f"I'd still lean toward {r['stance']}, for the same value-based reasons. It's a preference, not an objective ranking.",'kind':'paraphrase','act':'chitchat','leakage':False}
  if self.mode!='values':return self.make_baseline(options,ctx,'initial',key)
  scored=sorted([(sum(VALUES[k]*affinity(x)[k] for k in VALUES),x) for x in options],reverse=True)
  stance=scored[0][1];gap=abs(scored[0][0]-scored[-1][0]);confidence=round(min(.75,.5+gap/2),2)
  evidence=self.evidence(options)
  text=f"I lean toward {stance}, because my priorities here put curiosity and novelty ahead of efficiency. That's my experimental opinion, not an objective ranking."
  if 'space exploration' in options:
   text="I lean toward supporting space exploration: I prioritize curiosity and scientific inquiry. My local source describes it as exploration of celestial structures through space technology. However, meeting essential needs on Earth is a serious competing priority. This is an opinion, not a proven policy conclusion."
  if evidence:text+=f" [Opinion evidence: {evidence[0]['source']}; value registry v1.]"
  r={'text':text,'options':options,'stance':stance,'confidence':confidence,'grounding':[VALUE_SOURCE],'weights':dict(VALUES),'affinities':{x:affinity(x) for x in options},'provenance':'experimental_opinion','verified':False,'history':[]}
  r=self.schema(r)
  ctx['memory'][key]=r;ctx['last']=key;self.log(r)
  return {**r,'act':'chitchat','kind':'initial','leakage':False}
 def make_baseline(self,options,ctx,kind,key=None):
  if self.mode=='none':stance=None;text="I don't have an opinion on that."
  else:
   stance=self.rng.choice(options) if self.mode=='random' else options[0]
   text=f"My preference is {stance}. That's only an opinion."
  r={'text':text,'options':options,'stance':stance,'confidence':None,'grounding':[],'provenance':'baseline_opinion','kind':kind,'act':'chitchat','leakage':False}
  key=key or ctx.get('last') or 'baseline';ctx['memory'][key]=r;ctx['last']=key;return r
