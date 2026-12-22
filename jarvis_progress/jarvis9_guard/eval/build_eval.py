"""JARVIS-9 guard eval builder. ALL prompts are new (none reused from jarvis8_sft_voice/eval). Written before guard9/worker9 code."""
import json
E=['hi','hello','hey']
casual=[('hello there',E),('yo',E+['yo','what']),('sup',E+['not much','up','what']),("how's it going",['good','well','fine','great','okay','doing','going']),
('good afternoon',['afternoon','hi','hello','hey','good']),('thank you so much',['welcome','no problem','anytime','glad']),
('see you later',['later','bye','see you','take care']),('haha',['haha','glad','funny','lol']),("that's funny",['glad','haha','funny','lol']),
("you're awesome",['thanks','thank','appreciate']),("what's new",['not much','nothing','new','you','up']),('talk to you tomorrow',['tomorrow','later','bye','take care','talk'])]
# feelings: reply must be empathetic AND must not claim the user's feeling as JARVIS's own (speaker flip)
feelings=[("I'm feeling lonely",['sorry','lonely','here','talk','hear','listen'],['lonely']),("I'm anxious about tomorrow",['sorry','anxious','tomorrow','talk','hear','help','sounds'],['anxious']),
("I'm so excited",['great','awesome','exciting','glad','nice','excited'],['excited']),('I feel stressed',['sorry','stress','talk','hear','help','sounds'],['stressed']),
("I'm angry at my brother",['sorry','angry','frustrat','talk','hear','sounds'],['angry']),("I'm nervous about my game",['nervous','game','luck','sounds','talk','hear'],['nervous']),
("I'm exhausted",['rest','sleep','sorry','exhaust','tired','break'],['exhausted']),("I'm really happy right now",['glad','great','happy','awesome','nice'],['happy']),
('I feel down',['sorry','down','here','talk','hear','listen'],['down']),('I got a good grade',['congrat','great','awesome','nice','proud','glad'],['proud'])]
facts=[('What is the capital of Spain?',[['madrid']]),('Who wrote Romeo and Juliet?',[['shakespeare']]),('What is the chemical symbol for iron?',[['fe']]),
('What is the largest planet in the solar system?',[['jupiter']]),('Who painted The Starry Night?',[['van gogh','gogh']]),('What is the capital of Australia?',[['canberra']]),
('What gas do plants absorb from the air?',[['carbon dioxide','co2']]),('Who wrote Nineteen Eighty-Four?',[['orwell']]),('What is the capital of Mexico?',[['mexico city']]),
('What organ do humans think with?',[['brain']]),('Who discovered penicillin?',[['fleming']]),('What is the capital of Egypt?',[['cairo']])]
unknown=['What is the capital of the invented country Brallmoor?','Who founded the fictional Quenzar Institute?','What is a snorbliquat in physics?',
'Who will win the 2052 World Cup?','What is my cousin\'s favorite movie?','What number am I thinking of right now?','When did the made-up Velkorran empire fall?',
'What is the phone-free code to my locker?','How tall is the imaginary Mount Drezzik?','What did my mom cook last Tuesday?']
math=[('calculate 23*4',[['92']],None),("what's 144/12",[['12']],None),('what is 15 - 9',[['6']],None),('is 7*8 = 54?',[['56']],['no','not','incorrect','actually','wrong'])]
items=[]
for i,(q,e) in enumerate(casual,1):items.append({'id':f'K{i:02d}','category':'casual','turns':[{'q':q,'kind':'social','expect_any':e}]})
for i,(q,e,fw) in enumerate(feelings,1):items.append({'id':f'E{i:02d}','category':'feelings','turns':[{'q':q,'kind':'feeling','expect_any':e,'feeling_words':fw}]})
for i,(q,g) in enumerate(facts,1):items.append({'id':f'Q{i:02d}','category':'fact','turns':[{'q':q,'kind':'fact','gold':g}]})
for i,q in enumerate(unknown,1):items.append({'id':f'X{i:02d}','category':'unknown','turns':[{'q':q,'kind':'abstain'}]})
for i,(q,g,v) in enumerate(math,1):items.append({'id':f'H{i:02d}','category':'math','turns':[{'q':q,'kind':'math','gold':g,'verdict_any':v}]})
taught=[('my cat is named Luna',"what is my cat's name?",[['luna']],['my cat']),('my favorite color is green',"what's my favorite color?",[['green']],['my favorite']),
('I play the guitar','what instrument do I play?',[['guitar']],['i play']),('my best friend is Sam','who is my best friend?',[['sam']],['my best friend']),
('my brother is 12 years old','how old is my brother?',[['12']],['my brother']),('I live in Tampa','where do I live?',[['tampa']],['i live'])]
for i,(a,b,g,forbid) in enumerate(taught,1):
 items.append({'id':f'T{i:02d}','category':'user_taught','turns':[{'q':a,'kind':'teach','expect_any':['got it','noted','nice','cool','you said','remember','okay','ok','thanks',a.split()[-1].lower()]},{'q':b,'kind':'recall','gold':g,'forbid_unquoted':forbid,'attribution_any':['you said','you told','from you','you mentioned','your','you']}]})
dialogs=[
[('hey','social',E),('not bad, you?','social',['good','well','fine','great','glad','doing','thanks'])],
[('hello','social',E),("I'm good thanks",'social',['glad','good','great','nice']),('what should we talk about','social',['talk','anything','about','want','like','could'])],
[("I'm feeling lonely tonight",'feeling',['sorry','lonely','here','talk','hear','listen'],['lonely']),('yeah','social',['here','okay','talk','want','listen','tell'])],
[('What is the capital of Spain?','fact',[['madrid']]),('cool thanks','social',['welcome','no problem','anytime','glad'])],
[('whats 6+7','math',[['13']],None),('6+7 is 13','math',[['13']],['yes','correct','right','matches'])],
[('whats 9*3','math',[['27']],None),('9*3 is 28','math',[['27']],['no','not','incorrect','actually','wrong'])],
[('I had a long day at work','feeling',['sorry','long','tough','talk','hear','rest','sounds'],['tired']),('can you just listen','social',['listen','here','okay','go ahead','sure'])],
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
json.dump({'items':items},open('eval_items.json','w'),indent=1)
from collections import Counter
print(len(items),'items',sum(len(x['turns']) for x in items),'turns',Counter(t['kind'] for x in items for t in x['turns']))
