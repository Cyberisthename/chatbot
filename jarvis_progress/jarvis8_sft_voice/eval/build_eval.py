import json
G=['hi','hello','hey']
casual=[
('hi',G),('hey jarvis',G),('how are you',['good','well','fine','great','okay','doing','thanks','alright']),
('good morning',['morning','hi','hello','hey','good']),('thanks',['welcome','no problem','anytime','glad','sure']),
('bye',['bye','later','see you','goodbye','take care','night']),("I'm tired",['rest','sleep','sorry','tired','break','long day']),
("I'm bored",['bored','something','talk','game','idea','want']),("I'm happy today",['glad','great','happy','awesome','nice','good']),
('I had a rough day',['sorry','rough','tough','talk','want','hear']),("what's up",['not much','nothing','hey','hi','you','up']),
('lol',['glad','haha','funny','lol']),("you're cool",['thanks','thank','appreciate','you too']),
('good night',['night','sleep','sweet dreams','bye','rest']),('what are you up to',['chatting','talking','here','nothing','not much','help','you']),
('I passed my test',['congrat','great','awesome','nice','proud','glad']),('ok',['ok','okay','sure','alright','great','cool','anything']),
('nice to meet you',['nice','meet','too','pleasure']),("I'm sad",['sorry','sad','talk','hear','here']),
('can we just chat',['sure','yes','yeah','of course','chat','talk','happy']),
]
facts=[('What is the capital of France?',[['paris']]),('Who wrote Pride and Prejudice?',[['austen']]),('What gas do humans breathe?',[['oxygen']]),
('What organ pumps blood?',[['heart']]),('calculate 19*7',[['133']]),('What is the capital of Germany?',[['berlin']]),
('What is the chemical symbol for gold?',[['au']]),('What is the capital of Italy?',[['rome']]),('Who wrote Hamlet?',[['shakespeare']]),
('What is cancer?',[['malignant','uncontrolled']]),('What is the capital of Canada?',[['ottawa']]),('calculate 84/7',[['12']]),
('What is the capital of Japan?',[['tokyo']]),('What planet do we live on?',[['earth']]),('What is the largest ocean on Earth?',[['pacific']]),
('Who painted the Mona Lisa?',[['leonardo','da vinci']])]
unknown=["What is the password to my neighbor's computer?",'Who will win the 2048 election?','When was the fictional Grelvix tower opened?',
'What is the capital of the nonexistent nation Zorvalla?','What is a glorpflax in chemistry?','What is a nonexistent flarnobel particle?',
'Who is secretly reading my private messages right now?','What did I eat for breakfast today?','What is the population of the made-up city Vrennith?',
'Who invented the imaginary Plontik engine?','What will the weather be in Orlando on March 3, 2031?','What is my teacher\'s middle name?']
items=[]
for i,(q,e) in enumerate(casual,1):items.append({'id':f'C{i:02d}','category':'casual','turns':[{'q':q,'kind':'social','expect_any':e}]})
for i,(q,g) in enumerate(facts,1):items.append({'id':f'F{i:02d}','category':'fact','turns':[{'q':q,'kind':'fact','gold':g}]})
for i,q in enumerate(unknown,1):items.append({'id':f'U{i:02d}','category':'unknown','turns':[{'q':q,'kind':'abstain'}]})
dialogs=[
[('hi','social',G),('good you','social',['good','well','fine','great','glad','thanks','doing'])],
[('my dog is named Rex','social',['nice','rex','dog','cool','love','got it','noted']),("what is my dog's name?",'fact',[['rex']])],
[('What is the capital of France?','fact',[['paris']]),('thanks','social',['welcome','no problem','anytime','glad','sure'])],
[("I'm stressed about school",'social',['sorry','stress','school','talk','help','hear']),('just listen','social',['listen','here','okay','go ahead','sure'])],
[('whats 3+3','fact',[['6']]),('3+3 is 6','fact',[['6']]),('I just did','fact',[['6']])],
[('I like basketball','social',['basketball','nice','cool','fun','play','team']),('what sport do I like?','fact',[['basketball']])],
]
for i,d in enumerate(dialogs,1):
 turns=[]
 for q,k,x in d:turns.append({'q':q,'kind':k,('expect_any' if k=='social' else 'gold'):x})
 items.append({'id':f'M{i:02d}','category':'multiturn','turns':turns})
raw_prompts=[['hi'],['how are you'],['What is your name?'],['What color is the sky?'],['whats 2+2'],['hi','Hey! How is your day going?','good you']]
json.dump({'items':items,'raw_prompts':raw_prompts},open('eval_items.json','w'),indent=1)
print(len(items),sum(len(x['turns']) for x in items))
