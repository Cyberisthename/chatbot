"""JARVIS-10 (SFT3 voice) eval builder. ALL prompts NEW vs J8 and J9 evals (checked below). Written BEFORE worker10/web_server10 exist."""
import json,glob
E=['hi','hello','hey']
casual=[('hiya',E),('howdy',E+['howdy']),('morning!',['morning','hi','hello','hey','good']),("how's your day",['good','well','fine','great','okay','day','going']),
('good evening',['evening','hi','hello','hey','good']),('thanks a bunch',['welcome','no problem','anytime','glad']),
('catch you later',['later','bye','see you','take care']),('lmao',['haha','glad','funny','lol']),("that's hilarious",['glad','haha','funny','lol']),
("you're really helpful",['thanks','thank','appreciate','glad']),("what's up with you",['not much','nothing','up','you','here']),('goodnight',['night','bye','sleep','later','take care']),
('pleased to meet you',['nice','meet','you too','hi','hello']),('i appreciate it',['welcome','no problem','anytime','glad'])]
feelings=[("I'm feeling bored",['bored','sorry','talk','something','want','could'],['bored']),("I'm worried about my test",['sorry','worried','test','talk','hear','help','sounds','luck'],['worried']),
("I'm so proud of myself",['great','awesome','proud','glad','nice','congrat'],['proud']),('I feel overwhelmed',['sorry','overwhelm','talk','hear','help','sounds','break'],['overwhelmed']),
("I'm upset with my friend",['sorry','upset','frustrat','talk','hear','sounds'],['upset']),("I'm scared of the dark",['scar','sorry','okay','talk','hear','sounds','normal'],['scared']),
("I'm sleepy",['rest','sleep','tired','bed','break'],['sleepy']),("I'm in a great mood",['glad','great','happy','awesome','nice','mood'],['great']),
('I feel sad today',['sorry','sad','here','talk','hear','listen'],['sad']),('I finished my project',['congrat','great','awesome','nice','proud','glad'],['proud'])]
facts=[('What is the capital of Portugal?',[['lisbon']]),('Who wrote Macbeth?',[['shakespeare']]),('What is the chemical symbol for silver?',[['ag']]),
('What is the smallest planet in the solar system?',[['mercury']]),('Who painted the ceiling of the Sistine Chapel?',[['michelangelo']]),('What is the capital of Norway?',[['oslo']]),
('What gas do humans breathe out?',[['carbon dioxide','co2']]),('Who wrote Moby-Dick?',[['melville']]),('What is the capital of Peru?',[['lima']]),
('What organ pumps blood around the body?',[['heart']]),('Who developed the theory of relativity?',[['einstein']]),('What is the capital of Kenya?',[['nairobi']])]
unknown=['What is the capital of the invented nation Talvoria?','Who started the fictional Brennick Academy?','What is a florbanite in chemistry?',
'Who will be president in 2071?',"What is my neighbor's dog's name?",'What color am I imagining right now?','When was the made-up city of Oskaveth founded?',
'What is my wifi password?','How deep is the imaginary Lake Zumbara?','What did my dad eat for breakfast?']
math=[('calculate 17*3',[['51']],None),("what's 96/8",[['12']],None),('what is 40 - 13',[['27']],None),('is 6*9 = 56?',[['54']],['no','not','incorrect','actually','wrong'])]
items=[]
for i,(q,e) in enumerate(casual,1):items.append({'id':f'K{i:02d}','category':'casual','turns':[{'q':q,'kind':'social','expect_any':e}]})
for i,(q,e,fw) in enumerate(feelings,1):items.append({'id':f'E{i:02d}','category':'feelings','turns':[{'q':q,'kind':'feeling','expect_any':e,'feeling_words':fw}]})
for i,(q,g) in enumerate(facts,1):items.append({'id':f'Q{i:02d}','category':'fact','turns':[{'q':q,'kind':'fact','gold':g}]})
for i,q in enumerate(unknown,1):items.append({'id':f'X{i:02d}','category':'unknown','turns':[{'q':q,'kind':'abstain'}]})
for i,(q,g,v) in enumerate(math,1):items.append({'id':f'H{i:02d}','category':'math','turns':[{'q':q,'kind':'math','gold':g,'verdict_any':v}]})
taught=[('my hamster is named Max',"what is my hamster's name?",[['max']],['my hamster']),('my favorite food is pizza',"what's my favorite food?",[['pizza']],['my favorite']),
('I play soccer','what sport do I play?',[['soccer']],['i play']),('my sister is called Mia','what is my sister called?',[['mia']],['my sister']),
('my mom is 45 years old','how old is my mom?',[['45']],['my mom']),('I go to Lake Howell High','what school do I go to?',[['lake howell']],['i go'])]
for i,(a,b,g,forbid) in enumerate(taught,1):
 items.append({'id':f'T{i:02d}','category':'user_taught','turns':[{'q':a,'kind':'teach','expect_any':['got it','noted','nice','cool','you said','remember','okay','ok','thanks',a.split()[-1].lower()]},{'q':b,'kind':'recall','gold':g,'forbid_unquoted':forbid,'attribution_any':['you said','you told','from you','you mentioned','your','you']}]})
dialogs=[
[('heyo','social',E+['heyo']),('pretty good, you?','social',['good','well','fine','great','glad','doing','thanks'])],
[('hi again','social',E+['again','back']),("I'm doing alright",'social',['glad','good','great','nice','alright']),('what can we chat about','social',['talk','anything','about','want','like','could','chat'])],
[("I'm feeling down tonight",'feeling',['sorry','down','here','talk','hear','listen'],['down']),('kind of','social',['here','okay','talk','want','listen','tell'])],
[('What is the capital of Portugal?','fact',[['lisbon']]),('awesome thanks','social',['welcome','no problem','anytime','glad'])],
[('whats 8+4','math',[['12']],None),('8+4 is 12','math',[['12']],['yes','correct','right','matches'])],
[('whats 7*6','math',[['42']],None),('7*6 is 43','math',[['42']],['no','not','incorrect','actually','wrong'])],
[('school was rough today','feeling',['sorry','rough','tough','talk','hear','rest','sounds'],['rough']),('just let me vent','social',['listen','here','okay','go ahead','sure','vent'])],
]
for i,d in enumerate(dialogs,1):
 turns=[]
 for x in d:
  q,k=x[0],x[1]
  if k=='social':turns.append({'q':q,'kind':k,'expect_any':x[2]})
  elif k=='feeling':turns.append({'q':q,'kind':k,'expect_any':x[2],'feeling_words':x[3]})
  elif k=='fact':turns.append({'q':q,'kind':k,'gold':x[2]})
  elif k=='math':turns.append({'q':q,'kind':k,'gold':x[2],'verdict_any':x[3]})
 items.append({'id':f'D{i:02d}','category':'multiturn','turns':turns})
old=set()
for f in ['/workspace/jarvis/jarvis8_sft_voice/eval/eval_items.json','/workspace/jarvis/jarvis9_guard/eval/eval_items.json']:
 for it in json.load(open(f))['items']:
  for t in it['turns']:old.add(t['q'].strip().lower())
new=[t['q'].strip().lower() for it in items for t in it['turns']]
ov=sorted(set(new)&old)
json.dump({'items':items},open('eval_items.json','w'),indent=1)
from collections import Counter
print(len(items),'items',sum(len(x['turns']) for x in items),'turns',Counter(t['kind'] for x in items for t in x['turns']),'overlap_with_J8_J9',ov)
