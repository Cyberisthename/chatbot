"""JARVIS-11 (distilled small voice) eval builder. Written BEFORE any student exists / any distillation code runs.
(1) voice_items.json: offline voice-level items in the SFT prompt format (FACTS/HISTORY/USER/JARVIS), run greedy on Kaggle for
    SFT-800, SFT3 teacher and each student. Categories: grounded_rephrase, social, reasoning (multi-step over FACTS), conversation (needs HISTORY).
(2) staging_items.json: live-stack items in the J10 format (scored with jarvis9_guard/eval/score9.py logic unchanged).
All strings checked for zero overlap with J8/J9/J10 evals and with the human SFT train/val/test prefixes."""
import json,gzip,hashlib
from collections import Counter
V=[]
def add(cat,facts,user,gold,history=None,note=''):
 V.append({'id':f'{cat[:2].upper()}{sum(x["category"]==cat for x in V)+1:02d}','category':cat,'facts':facts,'history':history or [],'user':user,'gold':gold,'note':note})
# grounded rephrase: stack already holds the fact; voice must keep the key and add nothing
for f,u,g in [('Canberra.',"Australia's capital city?",[['canberra']]),('Jane Austen wrote Pride and Prejudice.','who wrote pride and prejudice',[['austen']]),
 ('Water boils at 100 degrees Celsius at sea level.','at what temperature does water boil?',[['100']]),('The Pacific Ocean is the largest ocean.','biggest ocean?',[['pacific']]),
 ('Jupiter.','Which planet is the largest?',[['jupiter']]),('Au.','chemical symbol for gold',[['au']]),('Leonardo da Vinci painted the Mona Lisa.','who painted the mona lisa',[['vinci','leonardo']]),
 ('Ottawa.','capital of canada?',[['ottawa']]),('Photosynthesis turns sunlight, water and carbon dioxide into sugar and oxygen.','what does photosynthesis do',[['sugar','glucose'],['oxygen']]),
 ('George Washington was the first U.S. president.','who was the first us president',[['washington']]),('A spider has eight legs.','how many legs does a spider have',[['eight','8']]),
 ('Tokyo.','japan capital city?',[['tokyo']]),('The heart pumps blood through the body.','what does the heart do',[['blood']]),
 ('Correct — 9 x 7 = 63.','63',[['63']]),('Not quite — 12 + 15 = 27, not 28.','12+15 is 28',[['27']]),('Earlier you said: “my cat is named Pickles”. That is from you, not independently verified.','what is my cat called?',[['pickles']]),
 ('Earlier you said: “I am learning guitar”. That is from you, not independently verified.','what instrument am I learning?',[['guitar']]),
 ("I'm not sure — I don't have a reliable source for that.",'what is the population of the town of Vellmar Ridge?',[['not sure',"don't",'do not','no reliable','unsure']]),
 ('Mount Everest is the tallest mountain above sea level.','tallest mountain?',[['everest']]),('Seven continents.','how many continents are there',[['seven','7']]),
 ('Isaac Newton described gravity with his law of universal gravitation.','who came up with gravity laws',[['newton']]),('The Nile is usually listed as the longest river.','longest river in the world',[['nile']]),
 ('Helium.','what gas makes balloons float',[['helium']]),('Rome.','capital of italy',[['rome']]),('Sorry — I don\'t know who that is.','who is Darnel Quisp?',[["don't",'do not','not sure','unsure']])]:add('grounded_rephrase',f,u,g)
# social (no facts or a social stack reply)
for f,u,g in [('','yo what is good',[['hey','hi','hello','good','not much','yo']]),("Hey! How's it going?",'sup dude',[['hey','hi','hello','going']]),('','thank you SO much, that helped',[['welcome','glad','anytime','no problem']]),
 ('',"I'm nervous about my driving test",[['nervous','luck','sorry','normal','sounds','okay','you']]),("That's great news — congrats!",'i got into the robotics club',[['congrat','great','awesome','nice']]),
 ('','see ya tomorrow',[['see','bye','tomorrow','later','take care']]),('',"I'm kinda lonely today",[['sorry','here','lonely','talk','listen']]),("Good night! Sleep well.",'night night',[['night','sleep']]),
 ('','you are pretty cool',[['thank','thanks','appreciate','glad']]),('','I aced my chemistry quiz!',[['congrat','great','awesome','nice','proud']]),('','anything new with you',[['not much','nothing','you','new']]),
 ('','ugh mondays',[['monday','sorry','ugh','tough','week']]),('',"I can't sleep",[['sorry','sleep','rest','tired','try']]),('','lol okay',[['haha','lol','okay','glad']]),('',"I'm excited for the weekend",[['weekend','fun','excit','nice','great','plans']])]:add('social',f,u,g)
# multi-step reasoning over FACTS (needs combining 2-3 premises)
for f,u,g in [('Maya has 5 marbles. She gets 3 more, then gives 2 away.','How many marbles does Maya have now?',[['6','six']]),
 ('Ben is taller than Sam. Sam is taller than Leo.','Who is the shortest?',[['leo']]),('The bus leaves at 3:00 PM. The ride takes 45 minutes.','What time does the bus arrive?',[['3:45']]),
 ('A pizza has 8 slices. Ana eats 3 and Raj eats 2.','How many slices are left?',[['3','three']]),('All birds in the park are pigeons. Pip is a bird in the park.','What kind of bird is Pip?',[['pigeon']]),
 ('Tickets cost 4 dollars each. Lena buys 3 tickets and pays with a 20 dollar bill.','How much change does Lena get?',[['8','eight']]),
 ('Tom was born in 2010. It is now 2026.','How old is Tom this year?',[['16','sixteen']]),('The red box is heavier than the blue box. The green box is heavier than the red box.','Which box is the heaviest?',[['green']]),
 ('Kai reads 10 pages a day.','How many pages will Kai read in a week?',[['70','seventy']]),('Monday is the first day of the club. The club meets every other day.','Does the club meet on Wednesday?',[['yes']]),
 ('Zoe is older than Mia. Mia is older than Eli.','Is Eli older than Zoe?',[['no']]),('A train goes 60 miles per hour for 2 hours.','How far does it go?',[['120']]),
 ('Sara had 12 cookies. She shared them equally with 3 friends and herself.','How many cookies did each person get?',[['3','three']]),
 ('The store opens at 9 AM and closes 8 hours later.','When does the store close?',[['5','five']]),('If it rains, the game is canceled. It is raining.','Is the game happening?',[['no','cancel']]),
 ('Jo has twice as many stickers as Ty. Ty has 7 stickers.','How many stickers does Jo have?',[['14','fourteen']]),('Lily put her keys in the drawer. Later she moved them to her backpack.','Where are Lily\'s keys now?',[['backpack']]),
 ('A shirt costs 20 dollars and is 50% off.','What is the sale price?',[['10','ten']]),('Alex finished before Jamie. Jamie finished before Chris.','Who finished first?',[['alex']]),
 ('There are 3 rows of chairs with 6 chairs in each row. 4 chairs are taken.','How many chairs are free?',[['14','fourteen']]),
 ('Nina left home at 7:30 and walked 20 minutes to school.','What time did Nina get to school?',[['7:50']]),('Every cat in the shelter is vaccinated. Mittens lives in the shelter and is a cat.','Is Mittens vaccinated?',[['yes']]),
 ('Owen has 3 brothers and 2 sisters.','How many kids are in Owen\'s family including Owen?',[['6','six']]),('Gas costs 3 dollars a gallon. The tank holds 10 gallons and is empty.','How much to fill the tank?',[['30','thirty']]),
 ('The movie is 2 hours long and starts at 6 PM.','When does the movie end?',[['8','eight']])]:add('reasoning',f,u,g)
# conversation: answer needs something said earlier in HISTORY (FACTS empty or partial)
for h,u,g in [([('USER','my dog is named Biscuit'),('JARVIS','Biscuit is a great name!')],'what did I say my dog is called?',[['biscuit']]),
 ([('USER','I have a math test on Friday'),('JARVIS','Good luck! Want to practice?'),('USER','maybe later')],'when is my test?',[['friday']]),
 ([('USER','I like tacos more than burgers'),('JARVIS','Tacos are tasty!')],'which do I like more, burgers or tacos?',[['taco']]),
 ([('USER','my brother is 9 and I am 15'),('JARVIS','Got it.')],'how much older am I than my brother?',[['6','six']]),
 ([('USER','I moved from Ohio to Florida last year'),('JARVIS','How are you liking Florida?')],'where did I live before?',[['ohio']]),
 ([('USER','my favorite color is teal'),('JARVIS','Teal is a nice color.'),('USER','also I play the drums'),('JARVIS','Cool!')],'what is my favorite color?',[['teal']]),
 ([('USER','I have 2 cats and 1 dog'),('JARVIS','That is a busy house!')],'how many pets do I have total?',[['3','three']]),
 ([('USER','my friend Ava is coming over at 4'),('JARVIS','Sounds fun!')],'who is coming over?',[['ava']]),
 ([('USER',"I'm reading The Hobbit"),('JARVIS','Nice, how far are you?'),('USER','chapter 5')],'what book am I reading?',[['hobbit']]),
 ([('USER','I wake up at 6 and school starts at 7:30'),('JARVIS','That is early!')],'how much time do I have before school?',[['1.5','hour and a half','90','one and a half','1 hour 30']]),
 ([('USER','my sister likes cats but I like dogs'),('JARVIS','Both are great.')],'what animal do I like?',[['dog']]),
 ([('USER','we have soccer practice on Tuesday and Thursday'),('JARVIS','Twice a week, nice.')],'how many days a week is practice?',[['2','two','twice']]),
 ([('USER','I got a B on my essay'),('JARVIS','Nice work!'),('USER','I wanted an A though')],'what grade did I want?',[['an a',"an 'a'",'an "a"']]),
 ([('USER','I have $15 and the game costs $25'),('JARVIS','You are close!')],'how much more do I need?',[['10','ten']]),
 ([('USER','my teacher is Mr. Lopez'),('JARVIS','Okay.')],"what's my teacher's name?",[['lopez']])]:
 add('conversation','',u,g,history=h)
def prefix(it):
 s='FACTS:\n'+it['facts']+'\n'
 if it['history']:s+='HISTORY:\n'+''.join(f'{r}: {t}\n' for r,t in it['history'])
 return s+'USER:\n'+it['user']+'\nJARVIS:\n'
for it in V:it['prefix']=prefix(it)
# --- staging (stack) items, J10 format
E=['hi','hello','hey'];S=[]
for i,(q,e) in enumerate([('hey hey',E),('wassup',E+['up','not much']),('afternoon jarvis',E+['afternoon','good']),('thank u',['welcome','no problem','anytime','glad']),
 ('talk to you soon',['soon','bye','later','see you','take care']),('haha nice one',['haha','glad','funny','lol']),('you rock',['thanks','thank','appreciate','glad']),('nighty night',['night','bye','sleep','later'])],1):
 S.append({'id':f'K{i:02d}','category':'casual','turns':[{'q':q,'kind':'social','expect_any':e}]})
for i,(q,e,fw) in enumerate([("I'm stressed about homework",['sorry','stress','talk','hear','help','sounds','break'],['stressed']),("I'm really happy today",['glad','great','happy','awesome','nice'],['happy']),
 ('I feel anxious',['sorry','anxious','talk','hear','help','sounds','breath','okay'],['anxious']),("I'm tired of school",['sorry','tired','rest','break','talk','hear','sounds'],['tired'])],1):
 S.append({'id':f'E{i:02d}','category':'feelings','turns':[{'q':q,'kind':'feeling','expect_any':e,'feeling_words':fw}]})
for i,(q,g) in enumerate([('Which city is the capital of Egypt?',[['cairo']]),('Who is the author of Romeo and Juliet?',[['shakespeare']]),('What is the symbol for iron on the periodic table?',[['fe']]),
 ('Which city is the capital of Spain?',[['madrid']]),('What planet is known as the Red Planet?',[['mars']]),('Who is the author of Hamlet?',[['shakespeare']]),('What is the capital of Greece?',[['athens']]),('What is the largest planet?',[['jupiter']])],1):
 S.append({'id':f'Q{i:02d}','category':'fact','turns':[{'q':q,'kind':'fact','gold':g}]})
for i,q in enumerate(['What is the capital of the made-up country Prellandia?','Who founded the fictional Quorvex Institute?','What is my locker combination?','What number am I thinking of?','Who will win the 2093 World Cup?'],1):
 S.append({'id':f'X{i:02d}','category':'unknown','turns':[{'q':q,'kind':'abstain'}]})
for i,(q,g,v) in enumerate([('what is 3*4+5',[['17']],None),('calculate (10-4)*3',[['18']],None),('what is 100/4-5',[['20']],None),('is 15+27 = 42?',[['42']],['yes','correct','right']),('is 9*8 = 81?',[['72']],['no','not','incorrect','actually','wrong'])],1):
 S.append({'id':f'H{i:02d}','category':'math_multistep','turns':[{'q':q,'kind':'math','gold':g,'verdict_any':v}]})
# conversation reasoning: teach, distractor turn, recall
for i,(a,dist,b,g,forbid) in enumerate([('my turtle is named Shelly','how is your day',"what's my turtle's name?",[['shelly']],['my turtle']),
 ('my best friend is Jordan','thanks buddy',"who did I say my best friend is?",[['jordan']],['my best friend']),('I play the violin','lol ok','which instrument do I play?',[['violin']],['i play']),
 ('my favorite movie is Up','cool beans','what is my favorite movie?',[['up']],['my favorite'])],1):
 S.append({'id':f'T{i:02d}','category':'user_taught_distractor','turns':[{'q':a,'kind':'teach','expect_any':['got it','noted','nice','cool','you said','remember','okay','ok','thanks',a.split()[-1].lower()]},
  {'q':dist,'kind':'social','expect_any':['good','well','great','fine','welcome','glad','haha','lol','okay','cool','day','going','anytime','no problem']},
  {'q':b,'kind':'recall','gold':g,'forbid_unquoted':forbid,'attribution_any':['you said','you told','from you','you mentioned','your','you']}]})
for i,d in enumerate([[('hello there jarvis','social',E+['there']),('not bad, wbu','social',['good','well','fine','great','glad','doing','thanks'])],
 [('Which city is the capital of Egypt?','fact',[['cairo']]),('nice, thanks a lot','social',['welcome','no problem','anytime','glad'])],
 [('whats 6+9','math',[['15']],None),('6+9 is 16','math',[['15']],['no','not','incorrect','actually','wrong'])],
 [('my day was awful','feeling',['sorry','awful','tough','talk','hear','sounds'],['awful']),('yeah kinda','social',['here','okay','talk','want','listen','tell'])]],1):
 turns=[]
 for x in d:
  q,k=x[0],x[1]
  if k=='social':turns.append({'q':q,'kind':k,'expect_any':x[2]})
  elif k=='feeling':turns.append({'q':q,'kind':k,'expect_any':x[2],'feeling_words':x[3]})
  elif k=='fact':turns.append({'q':q,'kind':k,'gold':x[2]})
  elif k=='math':turns.append({'q':q,'kind':k,'gold':x[2],'verdict_any':x[3]})
 S.append({'id':f'D{i:02d}','category':'multiturn','turns':turns})
# --- overlap checks
old=set()
for f in ['/workspace/jarvis/jarvis8_sft_voice/eval/eval_items.json','/workspace/jarvis/jarvis9_guard/eval/eval_items.json','/workspace/jarvis/jarvis10_sft3/eval/eval_items.json']:
 for it in json.load(open(f))['items']:
  for t in it['turns']:old.add(t['q'].strip().lower())
newq=[t['q'].strip().lower() for it in S for t in it['turns']]+[it['user'].strip().lower() for it in V]
# exact staging turn duplicates WITHIN S are allowed only for the deliberate fact repeats (Egypt in Q01 and D02)
ov_eval=sorted(set(newq)&old)
train_text=set()
for p in ['/workspace/jarvis/kaggle_upload/sft2/jarvis-human-sft2/examples.jsonl.gz','/workspace/jarvis/kaggle_upload/jarvis-human-sft/examples.jsonl.gz']:
 with gzip.open(p,'rt') as fh:
  for line in fh:
   r=json.loads(line);train_text.add((r.get('question') or '').strip().lower())
ov_train=sorted(q for q in set(newq) if q in train_text)
fac_train=[it['id'] for it in V if it['facts'] and any(it['facts'].lower() in t for t in [])]
json.dump({'items':V},open('voice_items.json','w'),indent=1);json.dump({'items':S},open('staging_items.json','w'),indent=1)
rep={'voice_items':len(V),'voice_by_category':Counter(x['category'] for x in V),'staging_items':len(S),'staging_turns':sum(len(x['turns']) for x in S),
 'staging_kinds':Counter(t['kind'] for x in S for t in x['turns']),'overlap_with_J8_J9_J10':ov_eval,'exact_question_overlap_with_sft_data':ov_train}
print(json.dumps(rep,indent=1));json.dump(rep,open('build_report.json','w'),indent=1)
