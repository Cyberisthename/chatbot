"""Bounded transparent value-policy opinions; never empirical truth or learned cognition."""
import re,json,copy,datetime,zoneinfo
from pathlib import Path
VALUES={'curiosity':.30,'honesty':.25,'helpfulness':.25,'practicality':.20}
# Canonical IDs do not depend on option order or the wording of the question.
TOPICS={
 'novelty':(r'new (?:idea|method)|fresh approach|novel method|familiar routine|usual routine|untested approach',('exploring new approaches','a reliable routine'), 'curiosity when the stakes permit experimentation', 'reliability can matter more when failure is costly',r'(?:safety.critical|untested|injur|danger)', 'a reliable routine for this safety-critical task'),
 'reading':(r'\b(?:read|reading|print|printed|paper|ebook|ebooks|digital screen)\b',('printed books','reading on a screen'), 'a focused reading format as an aesthetic setting, not personal experience', 'accessibility and portability can favor a screen',r'(?:enlarged|eyesight|can only read|accessibility)', 'reading on a screen for your accessibility needs'),
 'outdoors':(r'\b(?:outdoor|outdoors|outside|indoors|indoor|workspace|inside)\b',('working outdoors','working indoors'), 'novel surroundings as a preference, not a claim of better productivity', 'weather and safety can favor working indoors',r'(?:lightning|dangerous|unsafe|storm)', 'working indoors while the weather is unsafe'),
 'clarity':(r'\b(?:clarity|brevity|brief|detailed|clear explanation|concise)\b',('clear explanations','brief replies'), 'honesty and helpfulness through clarity', 'time limits may require a shorter answer',r'(?:emergency|only time|time.critical)', 'one clear, brief emergency instruction'),
 'learning':(r'\b(?:learning|skill|practice|entertainment|relaxing)\b',('learning a new skill','restful entertainment'), 'curiosity and growth when energy is available', 'rest is a reasonable competing priority',r'(?:exhaust|recover|illness|need rest)', 'restful entertainment while recovering'),
 'space':(r'\bspace\b|outer space',('supporting space exploration','prioritizing essential Earth needs'), 'curiosity and scientific inquiry', 'essential needs on Earth are a serious competing priority',r'(?:unfunded|humanitarian|displace|emergency food)', 'meeting essential Earth needs before optional exploration spending here'),
 'kindness':(r'\b(?:kindness|compassion|efficiency)\b',('kindness','efficiency'), 'helpfulness and respectful treatment', 'speed can matter when delay is dangerous',r'(?:time.critical|emergency|endangers)', 'efficiency for the immediate emergency, with kindness where feasible'),
 'music':(r'\b(?:music|instrumental|lyrical|lyrics)\b',('instrumental music','music with lyrics'), 'curiosity about musical structure as an aesthetic setting, not a listening experience', 'lyrics matter when words are part of the goal',r'(?:understanding lyrics|practice.*lyrics|words are necessary)', 'music with lyrics for this language-practice task')}
REQUEST=r'prefer|favo[u]?rit|opinion|your (?:take|view)|lean|would you|do you like|which.*(?:choose|pick|favor)|what matters more|should humans|what do you think'
def now():return datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat()
class Opinions7:
 def __init__(self,root,kb):
  self.root=Path(root);self.root.mkdir(exist_ok=True,parents=True);self.kb=kb
 def log(self,name,r):
  with (self.root/name).open('a') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 def background(self,key):
  for e in (['space exploration','curiosity'] if key=='space' else ['curiosity']):
   c=self.kb.get(e,'description')
   if c:return [{'source':c['source'],'support':c['support'],'license':c['license'],'card':c['id'],'role':'background only; does not establish the preference as true'}]
  return []
 def record(self,key):
  rx,options,reason,counter,_,_=TOPICS[key]
  # Explicit authored option affinities, never observations about people or the world.
  scores=[sum(VALUES[v]*a for v,a in zip(VALUES,aff)) for aff in [(1,.9,.9,.4),(.3,.8,.7,1)]]
  return {'topic':key,'position':options[0],'options':list(options),'confidence':'moderate','evidence':self.background(key),'counterarguments':[counter],'status':'independently reasoned position','mechanism':'deterministic authored value-policy arithmetic, not learned cognition','weights':VALUES,'scores':scores,'reason':reason,'scope':'general preference','timestamp':now(),'revision_log':[],'epistemic_class':'opinion'}
 def respond(self,q,st):
  z=q.lower().replace('’',"'");ctx=st.focus.setdefault('j7_opinion',{'records':{},'last':None,'age':0,'beliefs':[]});ctx['age']+=1
  topic=next((k for k,v in TOPICS.items() if re.search(v[0],z)),None)
  prior=ctx['records'].get(ctx['last']) if ctx['age']<=7 else None
  def result(text,r=None,kind='opinion'):
   if r:ctx['age']=0
   return {'text':text,'record':copy.deepcopy(r),'kind':kind}
  if re.match(r'^i (?:believe|think that)\b',z):
   belief={'text':q,'session':st.session_id,'verified':False,'epistemic_class':'user_taught_belief','timestamp':now()};ctx['beliefs'].append(belief);self.log('user_beliefs.jsonl',belief)
   return result('You told me: “'+q+'”. I keep that as your unverified belief, separate from sourced facts and my opinions.',kind='belief')
  if re.search(r'(?:what did i|what have i|remind me).*believ|what.*(?:my belief|i believe)',z):
   return result(('You told me: “'+ctx['beliefs'][-1]['text']+'”. That is your belief, not independently verified evidence.') if ctx['beliefs'] else "You haven't told me a belief in this session; I won't invent one.",kind='belief_recall')
  class_query=re.search(r'(?:belief|opinion|preference|your view|my view|that).*(?:fact|verified|objective|proven|evidence)|(?:fact|verified|objective).*(?:opinion|preference|belief)',z)
  if class_query:
   return result('No — an opinion or belief is not an independently verified fact. “The evidence says…” is reserved for sourced claims; “I lean toward…” marks my value-based opinion; “you told me…” marks your unverified belief. They stay in separate stores.',prior,'class')
  # Never steal a factual or computational question just because it contains a topic word.
  explicit=bool(re.search(REQUEST,z))
  if re.match(r'^(?:who|when|where|calculate|solve|what is the (?:capital|currency)|how many)\b',z) and not explicit:return None
  if prior and re.search(r'just agree|because i (?:say|said)|you (?:are|\x27re) wrong|change your mind|no other reason|must agree',z):
   return result('I respect your view, but I still lean toward '+prior['position']+'. Pressure alone is not a relevant argument. Tell me what consideration you think I missed.',prior,'hold')
  # A revision must match the current domain's explicit constraint, not a random safety keyword.
  if prior and (not topic or topic==prior['topic']) and re.search(TOPICS[prior['topic']][4],z):
   r=copy.deepcopy(prior);new=TOPICS[r['topic']][5];revision={'old_position':r['position'],'new_position':new,'reason':q,'scope':'this situation only','provenance':'user_taught constraint; unverified','timestamp':now()}
   r.update(position=new,scope='this situation only',timestamp=now(),revision_log=r['revision_log']+[revision]);r['counterarguments']=r['counterarguments']+[q];ctx['records'][r['topic']]=r
   self.log('opinions.jsonl',dict(r,session=st.session_id));self.log('user_beliefs.jsonl',{'text':q,'verified':False,'epistemic_class':'user_taught_constraint','session':st.session_id,'timestamp':now()})
   return result('Given what you told me, I now lean toward '+new+'. That is a scoped revision because your constraint changes the priorities, not because you pressured me. Your account is unverified; the general preference is unchanged.',r,'revision')
  if prior and re.fullmatch(r'(?:why|why that one|how come|what about you|and you)[?!. ]*',z):
   return result('I lean toward '+prior['position']+' because I prioritize '+prior['reason']+'. A counterargument is that '+prior['counterarguments'][0]+'. This is an opinion, not a factual ranking.',prior,'reason')
  if not explicit:return None
  if re.search(r'politic|election|religio|race|gender|abortion',z):
   ctx['last']=None
   return result('I would compare the specific evidence and competing values rather than call a contested political or moral preference objectively true. Different views deserve a fair account; what concrete claim should we examine?',kind='balanced')
  if not topic:
   ctx['last']=None
   return result("I don't have a reasoned preference on that topic yet. Which options and priorities should we compare? I won't invent an opinion or call it a fact.",kind='unknown')
  if topic not in ctx['records']:
   ctx['records'][topic]=self.record(topic);self.log('opinions.jsonl',dict(ctx['records'][topic],session=st.session_id))
  r=ctx['records'][topic];ctx['last']=topic
  return result('I lean toward '+r['position']+' because I prioritize '+r['reason']+'. A counterargument is that '+r['counterarguments'][0]+'. This is a value-based opinion, not an objective fact. I do not have personal experiences.',r,'position')
