"""Download open human-authored data once; no answer-time network dependencies."""
import requests,os,hashlib,json,datetime,tarfile,io
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo
H=os.path.dirname(__file__);os.makedirs(H+'/raw',exist_ok=True)
manifest=[]
def get(name,url,license):
 r=requests.get(url,timeout=90,headers={'User-Agent':'JarvisOfflineResearch/3.0 (personal offline knowledge experiment)' });r.raise_for_status()
 open(H+'/raw/'+name,'wb').write(r.content)
 manifest.append({'file':name,'url':url,'license':license,'bytes':len(r.content),'sha256':hashlib.sha256(r.content).hexdigest(),'downloaded_at':datetime.datetime.now(ZoneInfo('America/New_York')).isoformat()})
 print(name,len(r.content),flush=True);return r
for n,u,l in [
 ('squad-train.json','https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json','CC-BY-SA-4.0'),
 ('countries.json','https://raw.githubusercontent.com/mledoze/countries/master/countries.json','ODbL-1.0'),
 ('countries.LICENSE','https://raw.githubusercontent.com/mledoze/countries/master/LICENSE','ODbL-1.0'),
 ('elements.json','https://raw.githubusercontent.com/Bowserinator/Periodic-Table-JSON/master/PeriodicTableJSON.json','CC-BY-SA-3.0'),
 ('elements.LICENSE','https://raw.githubusercontent.com/Bowserinator/Periodic-Table-JSON/master/LICENSE.md','CC-BY-SA-3.0'),
 ('dialogue.LICENSE','https://raw.githubusercontent.com/facebookresearch/EmpatheticDialogues/main/LICENSE','CC-BY-NC-4.0'),
 ('empatheticdialogues.tar.gz','https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz','CC-BY-NC-4.0'),
]:
 try:get(n,u,l)
 except Exception as e:print('FAILED',n,type(e).__name__,str(e),flush=True)
# Generic curriculum, plus old dev weaknesses. No evaluation file is read by this program.
# Broad fixed list of people, events, basic scientific topics, literary works and landmarks.
titles='''Confucius|Socrates|Plato|Aristotle|Isaac Newton|Albert Einstein|Galileo Galilei|Charles Darwin|Marie Curie|Ada Lovelace|Alan Turing|Nikola Tesla|Michael Faraday|Alexander Graham Bell|Louis Pasteur|Gutenberg|Leonardo da Vinci|Michelangelo|Wolfgang Amadeus Mozart|Ludwig van Beethoven|Johann Sebastian Bach|William Shakespeare|Jane Austen|Charles Dickens|Leo Tolstoy|Fyodor Dostoevsky|Mark Twain|Homer|Virgil|Dante Alighieri|Miguel de Cervantes|Mary Shelley|Herman Melville|Charlotte Brontë|Emily Brontë|George Orwell|J. R. R. Tolkien|Ernest Hemingway|Victor Hugo|Simón Bolívar|George Washington|Abraham Lincoln|Napoleon|Mahatma Gandhi|Nelson Mandela|Martin Luther King Jr.|Julius Caesar|Augustus|Cleopatra|Genghis Khan|Joan of Arc|Queen Victoria|Elizabeth I|Alexander the Great|Battle of Waterloo|Norman Conquest|Battle of Hastings|Magna Carta|French Revolution|American Revolution|American Civil War|World War I|World War II|Fall of the Berlin Wall|Indian independence movement|Apollo 11|United States Declaration of Independence|RMS Titanic|Great Expectations|A Tale of Two Cities|Oliver Twist|David Copperfield|Pride and Prejudice|Sense and Sensibility|Emma (novel)|Persuasion (novel)|Moby-Dick|Frankenstein|Dracula|The Hobbit|The Lord of the Rings|The Silmarillion|Animal Farm|Nineteen Eighty-Four|Jane Eyre|Wuthering Heights|Don Quixote|The Odyssey|Iliad|Hamlet|Macbeth|Romeo and Juliet|The Divine Comedy|Les Misérables|The Old Man and the Sea|On the Origin of Species|Mona Lisa|Eiffel Tower|Taj Mahal|Mount Everest|Pacific Ocean|Atlantic Ocean|Indian Ocean|Nile|Amazon River|Sahara|Earth|Mercury (planet)|Venus|Mars|Jupiter|Saturn|Uranus|Neptune|Sun|Moon|Solar System|Photosynthesis|DNA|RNA|Water|Oxygen|Gravity|Speed of light|Electric resistance|Heart|Cell (biology)|Evolution|Atom|Electron|Proton|Neutron|Energy|Thermodynamics|Electricity|Magnetism|Pi|Pythagorean theorem|Tokyo|Kyoto|Paris|Rome|London|New York City|Beijing|Cairo|Ottawa|Canberra|Brasília|Nairobi|Salzburg|Vienna|Woolsthorpe-by-Colsterworth|Qufu|Salvador Dalí|Vincent van Gogh|Pablo Picasso|Buddha|Laozi|René Descartes|Immanuel Kant|David Hume|Karl Marx|Sigmund Freud|Florence Nightingale|Amelia Earhart|Rosa Parks|Wright brothers|Printing press|Industrial Revolution|Renaissance|Reformation|Ottoman Empire|Mongol Empire|Roman Empire|Ancient Egypt|Ancient Greece|China|India|Japan|Italy|Germany|France|Canada|Australia|Brazil|South Africa'''.split('|')
open(H+'/CURRICULUM.txt','w').write('\n'.join(titles)+'\n')
def wiki(title):
 url='https://en.wikipedia.org/wiki/'+requests.utils.quote(title.replace(' ','_'),safe='()_')
 try:
  r=requests.get(url,timeout=35,headers={'User-Agent':'JarvisOfflineResearch/3.0'});r.raise_for_status()
  b=BeautifulSoup(r.content,'html.parser')
  for tag in b.select('sup,.mw-editsection,style,script'):tag.decompose()
  box=b.select_one('table.infobox')
  data=[]
  if box:
   for row in box.select('tr'):
    th=row.find('th');td=row.find('td')
    if th and td:data.append([th.get_text(' ',strip=True),td.get_text(' ',strip=True)])
  container=max(b.select('.mw-parser-output'),key=lambda x:len(x.select('p')),default=b)
  paras=[p.get_text(' ',strip=True) for p in container.find_all('p',recursive=False)]
  if not paras:paras=[p.get_text(' ',strip=True) for p in container.select('p')]
  lead=[p for p in paras if len(p)>80][:4]
  return {'title':title,'source':url,'license':'CC-BY-SA-4.0','html_sha256':hashlib.sha256(r.content).hexdigest(),'infobox':data,'lead':lead,'downloaded_at':datetime.datetime.now(ZoneInfo('America/New_York')).isoformat()}
 except Exception as e:return {'title':title,'source':url,'error':type(e).__name__+': '+str(e)}
with open(H+'/wiki_articles.jsonl','w') as fh:
 for i,a in enumerate(ThreadPoolExecutor(max_workers=5).map(wiki,titles)):
  fh.write(json.dumps(a,ensure_ascii=False)+'\n');fh.flush()
  if i%20==0 or 'error' in a:print('wiki',i,a['title'],a.get('error','OK'),flush=True)
json.dump(manifest,open(H+'/DOWNLOADS.json','w'),indent=2)
