"""CPU TF-IDF/logistic dialogue-act training; Taskmaster weak labels + disclosed authored augmentation.
Never reads eval/ or any held-out session. No external teacher/model/API.
"""
import os,sys,json,re,hashlib,time,collections,datetime,zoneinfo
from pathlib import Path
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H));from j5.acts import normalize,expectation,features,rules
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,accuracy_score
import joblib
src=H.parent/'jarvis4_world/knowledge/raw/taskmaster.json';source=json.loads(src.read_text());rows=[]
# Human data is annotated for API slots, not native DAs. These labels are explicitly heuristic.
for conv in source:
 last='';prevact='NONE'
 for u in conv.get('utterances',[]):
  text=u.get('text','').strip()
  if u.get('speaker')=='ASSISTANT':last=text;continue
  if len(text)>240 or not text:continue
  exp=expectation(last)['kind'];label=rules(text,exp)
  if not label:
   if re.match(r'^(?:what|where|who|when|why|which|how|can|could|do|does|is|are)\b',normalize(text),re.I):label='FACT'
   elif u.get('segments'):label='DETAIL'
   elif len(text.split())<18:label='DETAIL'
  if not label:continue
  rows.append({'text':text,'expectation':exp,'previous':last,'previous_act':prevact,'label':label,'group':'tm:'+conv['conversation_id'],'license':'CC-BY-4.0','labeling':'rule-derived weak dialogue act; original segment/API labels retained in source'});prevact=label
# Authored augmentation teaches state-dependent readings missing from task-oriented transactional corpus.
# Includes the reported DEV phrase good you, never any evaluation-file text.
banks={
'GREET':['hi','hello','hey','heya','hiya','yo','good morning','good evening','hey friend','hello Jarvis','howdy'],
'RECIPROCAL':['good you','fine you','not too bad and you','wbu','hbu','how about yourself','and you?','yourself?','how are you doing','doing well, you?','okay and yourself','nm u','you?','good, how are you'],
'WELLBEING_POS':['good','decent','fine','all right','not bad','great','awesome','pretty good','just chilling','a pleasant day'],
'SOCIAL_STATE':['I am tired','I feel sad','been a hard day','feeling overwhelmed','I am happy','excited about my project','I am proud','I am hungry','I feel nervous','I am bored','not feeling great','things are frustrating','I am lonely','I am exhausted'],
'PERSONAL':['I am learning guitar','I like drawing','my cat has a funny name','I made a model plane','my hobby is knitting','I had a good lunch','just watching videos','taking a break','I enjoy running','I am practicing a sport'],
'ACK':['okay','k','kk','bet','cool','got it','I see','sounds good','right','sure thing','understood','same','same here','kinda','sorta','alright','that makes sense','yup cool'],
'YES':['yes','yeah','yep','yup','sure','absolutely','yes please','lets do that'],
'NO':['no','nah','nope','not now','not really','no thanks','maybe later'],
'UNCERTAIN':['idk','I dunno','not sure','I do not know','no idea','hard to say','maybe'],
'QUIET':['nm','nothing much','not a lot','not much happening','nothing special','just relaxing'],
'LAUGH':['lol','lmao','haha','hahaha','that is funny','lol okay'],
'EMPHASIS':['fr','for real','seriously','literally','exactly','so true'],
'SUPPORT_LISTEN':['just listen','I want to vent','just somebody to listen','let me talk','can you hear me out'],
'SUPPORT_DISTRACT':['distract me','a distraction','lets talk about something else','something fun please','help take my mind off it'],
'SUPPORT_IDEAS':['give me some ideas','some advice','suggest something','what could I try','ideas please'],
'TOPIC_CHANGE':['lets talk about books','switch to games','new topic: cooking','change the subject to art','switching topics to school','anyway lets talk about music','back to my day','lets switch gears'],
'DETAIL':['mostly the noise','the ending was my favorite','because it was fun','at home','the people','just wanted to share','especially the beginning','the difficult part','for a while'],
'PRACTICE':['can we practice','lets practice arithmetic','another one','one more please','give me a practice problem','can we practice addition'],
'THANKS':['thanks','thank you','thx','ty','appreciate it','thanks for chatting'],
'BYE':['bye','see you','goodnight','catch you later','goodbye'],
'FACT':['what is gravity','where is Canada','when did this happen','which gas do humans breathe','what organ pumps blood','what is the capital of Germany','why does light bend'],
}
expectations={'NONE':'','WELLBEING':'How has your day been?','ACTIVITY':'What are you up to?','SUPPORT_CHOICE':'Would you like ideas, a distraction, or someone to listen?','DETAIL':'What part would you like to share?','TEACH_OR_DECLINE':'Want to tell me the answer?','OPEN_REPLY':'What is on your mind?'}
for label,texts in banks.items():
 for i,text in enumerate(texts):
  for exp,previous in expectations.items():
   if label.startswith('SUPPORT_') and exp!='SUPPORT_CHOICE':continue
   if label=='WELLBEING_POS' and exp!='WELLBEING':continue
   for punct in ['', '!', '.']:
    rows.append({'text':text+punct,'expectation':exp,'previous':previous,'previous_act':'chitchat','label':label,'group':f'authored:{label}:{i}','license':'CC0-1.0','labeling':'authored training augmentation, not independent human dialogue'})
# Deterministic group split prevents neighboring utterances from crossing splits.
def test(r):return int(hashlib.sha256(r['group'].encode()).hexdigest()[:8],16)%5==0
tr=[r for r in rows if not test(r)];va=[r for r in rows if test(r)];
# Rebalance very dominant human DETAIL examples without duplicating validation.
rng=__import__('random').Random(317);by=collections.defaultdict(list)
for r in tr:by[r['label']].append(r)
tr=[]
for lab,rs in by.items():rng.shuffle(rs);tr+=rs[:4500]
def feat(r):return features(r['text'],r['expectation'],r['previous_act'],r['previous'])
pipe=Pipeline([('features',FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),max_features=22000,sublinear_tf=True)),('character',TfidfVectorizer(analyzer='char_wb',ngram_range=(2,4),max_features=24000,sublinear_tf=True))])),('classifier',LogisticRegression(max_iter=500,C=2.5,class_weight='balanced',random_state=317,solver='lbfgs'))]);t=time.perf_counter();pipe.fit([feat(r) for r in tr],[r['label'] for r in tr]);pred=pipe.predict([feat(r) for r in va]);model=H/'models/context_intent.joblib';joblib.dump(pipe,model,compress=3)
for name,rs in [('train',tr),('validation',va)]:
 (H/f'data/{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs))
report={'trained_at':datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat(),'model':'word/char TF-IDF + class-balanced logistic regression','context_features':['expected next act','previous act','previous assistant question'],'source':'Taskmaster-1 WOz, Bill Byrne et al./Google LLC, CC-BY-4.0; API-slot annotations, rule-derived DAs','raw_source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'raw_conversations':len(source),'rows_total':len(rows),'train_rows':len(tr),'validation_rows':len(va),'train_sources':dict(collections.Counter(r['license'] for r in tr)),'train_class_counts':dict(collections.Counter(r['label'] for r in tr)),'split':'SHA256 conversation/family group modulo5; validation group never trains','group_overlap':len({r['group'] for r in tr}&{r['group'] for r in va}),'validation_accuracy':accuracy_score([r['label'] for r in va],pred),'validation_report':classification_report([r['label'] for r in va],pred,output_dict=True,zero_division=0),'seconds':time.perf_counter()-t,'model_bytes':model.stat().st_size,'model_sha256':hashlib.sha256(model.read_bytes()).hexdigest(),'note':'Weak-label agreement, not independent DA accuracy; synthetic authored examples are disclosed. No held-out benchmark read.'};(H/'models/TRAINING_REPORT.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='validation_report'},indent=2))
