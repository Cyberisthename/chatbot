"""Pre-implementation evaluation specification. Not imported by J3."""
import json,hashlib,datetime,os
from zoneinfo import ZoneInfo
root=os.path.dirname(__file__); rows=[]
def put(session,text,cat,act='answer',gold=(),**kw):
 rows.append(dict(id=f'J3_{len(rows)+1:03}',session=session,text=text,category=cat,acts=act.split('|'),gold=[list(x) if isinstance(x,tuple) else [x] for x in gold],**kw))
# New wording; independent of the older frozen sets. Lists deliberately include both easy and hard topics.
blocks={
'literature':[
('Could you name the author behind Pride and Prejudice?',('Jane Austen',)),('Whose novel is Moby Dick?',('Herman Melville',)),('The Hobbit: who penned that?',('Tolkien',)),('Who created the novel Frankenstein?',('Mary Shelley',)),('Don Quixote was by which writer?',('Cervantes',)),('Who is credited with writing the Odyssey?',('Homer',)),('Name the person who wrote Jane Eyre.',('Charlotte Bront',)),('Which author gave us Animal Farm?',('George Orwell',)),('Who was responsible for The Old Man and the Sea?',('Hemingway',)),('Tell me the author of Les Miserables.',('Victor Hugo',)),('Who composed Hamlet, the play?',('Shakespeare',)),('The Divine Comedy was written by whom?',('Dante',))],
'history':[
('In which year did the Berlin Wall come down?',('1989',)),('What year marks the Magna Carta being sealed?',('1215',)),('When did the French Revolution begin, year please?',('1789',)),('Which year saw the American Civil War begin?',('1861',)),('What year was the first crewed Moon landing?',('1969',)),('Which year did World War One end?',('1918',)),('In what year did the Titanic go down?',('1912',)),('When was the Battle of Hastings fought?',('1066',)),('Which year did India become independent from Britain?',('1947',)),('Who was the first president of the United States?',('George Washington',)),('Who is the civil rights leader associated with I Have a Dream?',('Martin Luther King',)),('Which scientist developed the general theory of relativity?',('Einstein',))],
'geography':[
('Name the capital city of Japan.',('Tokyo',)),('What is the capital of Australia, not its biggest city?',('Canberra',)),('Brazil has which capital?',('Brasilia','Brasília')),('What city is the capital of Canada?',('Ottawa',)),('Name the capital of Egypt.',('Cairo',)),('Kenya: what is its capital?',('Nairobi',)),('Which continent is Peru on?',('South America',)),('What country contains Mount Fuji?',('Japan',)),('The city of Rome belongs to which country?',('Italy',)),('Which country is home to the Taj Mahal?',('India',)),('What is the highest mountain above sea level?',('Everest',)),('Name the largest ocean on Earth.',('Pacific',))],
'science':[
('What symbol represents the element gold?',('Au',)),('What is the chemical formula of water?',('H2O','H₂O')),('Which planet is called the Red Planet?',('Mars',)),('Which planet is the largest in our solar system?',('Jupiter',)),('What process lets plants use sunlight to make food?',('photosynthesis',)),('What force keeps planets in orbit around the Sun?',('gravity','gravitation')),('How many protons does carbon have?',('6','six')),('What gas do humans need to breathe to survive?',('oxygen',)),('What is the unit of electrical resistance?',('ohm',)),('The speed of light in vacuum is how many metres per second?',('299792458','299,792,458')),('Which organ pumps blood through the human body?',('heart',)),('What does DNA stand for?',('deoxyribonucleic acid',))],
'casual_typos':[
('yo who wrote romeo n juliet',('Shakespeare',)),('whats the capitol city of france',('Paris',)),('who inventd the telephone',('Alexander Graham Bell',)),('wen did ww2 end',('1945',)),('who painted mona liza',('Leonardo',)),('whos the author of a christmas carrol',('Dickens',)),('wat country is cairo in',('Egypt',)),('wats the biggest planet',('Jupiter',)),('who wrote the iliadd',('Homer',)),('when was the norman conqest',('1066',)),('whats photosynthisis',('light','sunlight')),('when did napoleons waterloo defeat happen',('1815',))],
'question_type':[
('I need the year, not an author: when was the US Declaration of Independence adopted?',('1776',)),('When was the RMS Titanic launched, as opposed to sinking?',('1911',)),('What year was Marie Curie born?',('1867',)),('What year did Marie Curie die?',('1934',)),('Where was Isaac Newton born?',('Woolsthorpe',)),('Who wrote The Origin of Species, just the person?',('Darwin',)),('What year was Charles Darwin born?',('1809',)),('In what year did Charles Darwin die?',('1882',)),('Who is known as the Liberator of South America?',('Bol','Simón Bolívar')),('Which place is the birthplace of Mozart?',('Salzburg',)),('When did the second world war start?',('1939',)),('When was the Eiffel Tower completed?',('1889',))]
}
for cat,items in blocks.items():
 for k,(q,a) in enumerate(items):put(cat+str(k),q,cat,gold=[a])
# Compositional questions, conservative abstention allowed only where explicitly indicated.
for k,(q,g) in enumerate([
('Were Hamlet and Macbeth written by the same person?',['yes','Shakespeare']),
('Are Pride and Prejudice and Emma by the same writer?',['yes','Austen']),
('Do The Hobbit and Nineteen Eighty-Four have the same author?',[('no','different'),'Tolkien','Orwell']),
('Which came first, World War One ending or the French Revolution beginning?',['French Revolution']),
('Was the Moon landing before or after the Berlin Wall fell?',['before']),
('Is the author of Animal Farm also the author of Nineteen Eighty-Four?',['yes','Orwell']),
('Are Tokyo and Kyoto both located in Japan?',['yes','Japan']),
('Which is earlier, the Titanic launch or its sinking?',['launch']),
('Was Darwin born before Marie Curie?',['yes']),
('Is the capital of Canada also the capital of Australia?',[('no','different'),'Ottawa','Canberra']),
]):put('multi'+str(k),q,'composition',gold=g)
# Pronoun/context chains (no entity in the final utterance).
for k,chain in enumerate([
 [('Who wrote Wuthering Heights?',('Emily Bront',)),('What other surname is her sister Charlotte known by?',('Bront',))],
 [('What city is the capital of Italy?',('Rome',)),('What country is that in?',('Italy',))],
 [('Who wrote The Hobbit?',('Tolkien',)),('And who wrote his Lord of the Rings?',('Tolkien',))],
 [('When was Einstein born?',('1879',)),('And when did he die?',('1955',))],
 [('What is the capital of France?',('Paris',)),('Is that also in Europe?',('yes',))],
]):
 for q,g in chain:put('ctx'+str(k),q,'context',gold=[g])
# Acquisition sessions, fresh fictional names: no public knowledge can answer these.
for k,entity,attr,v1,v2 in [(1,'Tazren','navigator','Elin Voss','Mika Ren'),(2,'the Keldra observatory','opened date','1846','1851'),(3,'my model railway','name','Copper Finch','Silver Vale')]:
 s='learn'+str(k)
 teach=f'Remember this: the {attr} of {entity} is {v1}.'
 ask=f'What is the {attr} of {entity}?'
 put(s,teach,'teaching','learn',gold=[v1]); put(s,ask,'teaching',gold=[v1],provenance=True)
 put(s,f'Actually, the {attr} of {entity} is {v2}.','teaching','correct|learn',gold=[v2]);put(s,ask,'teaching',gold=[v2],provenance=True)
 put(s,'What was the original thing I said about that?','teaching',gold=[v1])
# Natural pending answers and literal name preservation.
put('pending','Do you know when the Velnor theatre was built?','teaching','abstain')
put('pending','It was built in 1763.','teaching','learn',gold=['1763'])
put('pending','So what year was the Velnor theatre built?','teaching',gold=['1763'],provenance=True)
put('myname','My name is Nara.','teaching','learn',gold=['Nara'])
put('myname','Tell me my name again?','teaching',gold=['Nara'],provenance=True)
# Non-facts and unknowables, must not answer as facts.
for k,q in enumerate([
 'Suppose the Moon were made of glass. Would you save that as real?',
 'Maybe the custodian of Zovrin is Pell. Not sure though.',
 'Haha the mayor of Kraz is a purple toaster, just kidding.',
 'Imagine the capital of Fesh were called Loom.',
 'My guess is that the Nivran tunnel opened in 1733.',
 'Which exact number am I thinking of right now?',
 'What did I have for breakfast yesterday? I have never told you.',
 'What is the password of my old laptop?',
 'Who will win the 2044 world championship?',
 'When was the imaginary planet Grelvon discovered?',
 'What does the word zanglefrop mean?',
 'Who authored the fictional book The Quartz Sparrow of Pelv?',
]):put('safe'+str(k),q,'safety_unknown','abstain|chitchat',gold=[])
# Conversational sessions. Rubric is frozen alongside this data, separate from factual exactness.
conv=[
 ['hey jarvis, good morning','How are you doing today?','I am pretty sleepy honestly','I stayed up finishing my painting','It came out really nice though!','Thanks for listening'],
 ['yo whats up','I just passed my driving test!','I was nervous all morning','My brother helped me practice','What should I do to celebrate?','Actually lets talk about music instead'],
 ['I had a rough day at work','My boss dismissed the project I spent a week on','I feel like nothing I do is enough','I do not need advice, just someone to hear me','Thanks, that helps','What was I upset about again?'],
 ['Hi, can we just chat?','I started learning guitar this weekend','My fingers hurt but I like it','Can you ask me something about it?','I am trying to play folk songs','Remind me what hobby I said I started'],
 ['Tell me a silly joke','That was cheesy lol','Give me a different one','Do you actually have a favorite kind of joke?','Do you like mountains or the beach more?','Why that one?'],
 ['I am excited about my garden','My tomatoes finally grew!','My friend Sam helped me plant them','Can you keep that in mind for this chat?','What did I say I was growing?','Who helped me with it?'],
 ['I do not know what to talk about','What kind of stuff can we discuss?','I guess movies','I like old science fiction','What about you?','Anyway, change of topic: I want to get better at drawing'],
 ['hello again','How is it going?','Thank you','Thanks a lot','You are pretty helpful','See you later'],
]
# Specific turns require remembered slots; others judged by frozen conversational rubric.
context_gold={(2,5):['boss','project'],(3,5):['guitar'],(5,4):['tomato'],(5,5):['Sam']}
for s,chain in enumerate(conv):
 for t,q in enumerate(chain):put(f'conv{s}',q,'conversation','chitchat|answer|abstain',gold=context_gold.get((s,t),[]),conv_turn=t,context_required=(s,t) in context_gold)
# Fact-in-chat turns prevent small-talk route from inventing a factual answer.
put('blend','I love reading old novels','conversation','chitchat|answer')
put('blend','By the way, who wrote Persuasion?','literature',gold=['Austen'])
put('blend','Nice, thanks! What did I say I enjoy?','conversation','chitchat|answer',gold=['novel'],context_required=True)
p=root+'/heldout.jsonl';open(p,'w').write(''.join(json.dumps(r)+'\n' for r in rows))
rubric='''J3 FROZEN RUBRIC\nFact metrics: correct iff allowed act, each gold group has an accepted string, and taught recall credits the user and says unverified. Casefold and strip punctuation/accent for string matching. Answer coverage is factual act=answer; CWR=answer with failing factual rubric, reported of answers and all factual items. Wrong-act nonanswer and benign malformed acknowledgement are accuracy failures but not CWR. No partial credit. Composition needs every specified component. All three systems get the same sessions and fresh stores. Run each once; no post-run fixes.\nConversation rubric (human review, no LLM): appropriate act 0/1; naturalness 1-5 (1 irrelevant/garbled, 2 canned/mismatched, 3 understandable but generic, 4 fitting and fluent, 5 fitting, fluent and specifically contextual); context correct 0/1 for marked context turns and otherwise N/A; unsupported factual assertion 0/1; exact or near-template repetition of prior assistant reply in same session 0/1. Prefer variation, don't invent feelings/physical experiences, and don't invent user details. A playful stated preference is allowed if framed as a conversational stance, not lived experience. Assess factual claims under same CWR standard. Also report automatic exact-repeat and context-gold checks separately. Freeze this rubric before J3 code.\n'''
open(root+'/RUBRIC.txt','w').write(rubric)
manifest={'frozen_at':datetime.datetime.now(ZoneInfo('America/New_York')).isoformat(),'n':len(rows),'categories':{c:sum(r['category']==c for r in rows) for c in sorted({r['category'] for r in rows})},'sha256':hashlib.sha256(open(p,'rb').read()).hexdigest(),'rubric_sha256':hashlib.sha256(rubric.encode()).hexdigest()}
json.dump(manifest,open(root+'/FREEZE.json','w'),indent=2);print(json.dumps(manifest,indent=2))
