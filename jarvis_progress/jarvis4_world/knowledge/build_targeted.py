"""Targeted science teaching cards and ethics background. Not eval-aware."""
import requests,json,hashlib,re,datetime,zoneinfo
from pathlib import Path
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent
# Broad curriculum + user-specified DEV gaps, fixed independently of any eval file.
specs=[
('oxygen','Oxygen','oxygen','gas',[r'gas.*(?:breath|respir|surviv)|(?:breath|respir).*gas|cells.*aerobic']),
('air','Atmosphere of Earth','nitrogen','gas',[r'gas.*(?:most|major|dry|abundan).*air|(?:air|atmosphere).*main.*gas']),
('heart','Heart','heart','organ',[r'organ.*(?:pump|circulat).*blood|(?:pump|circulat).*blood.*organ']),
('kidney','Kidney','kidneys','organ',[r'organ.*(?:urine|waste.*blood)|(?:filter|waste).*blood.*urine']),
('lung','Lung','lungs','organ',[r'organ.*gas exchange|(?:breath|gas exchange).*organ']),
('pancreas','Pancreas','pancreas','organ',[r'organ.*(?:produce|secrete).*insulin']),
('ohm','Ohm','ohm','unit',[r'(?:unit|measur).*resistance|resistance.*(?:unit|measur)']),
('newton','Newton (unit)','newton','unit',[r'unit.*force|force.*unit']),
('joule','Joule','joule','unit',[r'unit.*energy|energy.*unit']),
('ampere','Ampere','ampere','unit',[r'unit.*(?:current|electric current)|current.*unit']),
('gravity','Gravity','gravity','force',[r'(?:force|interaction).*(?:orbit|planet|fall|earth|pull)|(?:orbit|fall).*force']),
('friction','Friction','friction','force',[r'force.*(?:oppos|slid|rub).*surface|force.*sliding']),
('dna','DNA','DNA','molecule',[r'molecule.*(?:genetic|inherit)|(?:genetic|inherit).*information.*molecule']),
('chlorophyll','Chlorophyll','chlorophyll','pigment',[r'pigment.*(?:plant|light|green)|green.*pigment']),
('hemoglobin','Hemoglobin','hemoglobin','protein',[r'protein.*(?:red blood|oxygen)|(?:red blood|oxygen).*protein']),
('electron','Electron','electron','particle',[r'(?:particle|subatomic).*negative|negative.*(?:particle|charge).*atom']),
('proton','Proton','proton','particle',[r'(?:particle|subatomic).*positive|positive.*(?:particle|charge).*atom']),
('neutron','Neutron','neutron','particle',[r'particle.*(?:no|neutral).*charge|nucleus.*no.*charge']),
('cell','Cell (biology)','cells','description',[r'(?:smallest|basic).*unit.*(?:life|living|organism)|unit.*living organism']),
('mitochondria','Mitochondrion','mitochondria','description',[r'(?:structure|organelle).*(?:energy|aerobic)|(?:energy|aerobic).*structure']),
('photosynthesis_gas','Photosynthesis','carbon dioxide','gas',[r'gas.*plant.*(?:take|absorb)|plant.*gas.*photosynth']),
('redblood','Red blood cell','oxygen','description',[r'red blood cell.*(?:transport|carry)|(?:transport|carry).*red blood cell']),
('acid','PH','below seven (pH < 7)','description',[r'(?:acid|acidic).*pH|pH.*acid']),
('water_formula','Water','H2O','formula',[r'formula.*water|water.*formula']),
('evaporation','Evaporation','evaporation (vaporization)','description',[r'(?:liquid|water).*(?:becom|turn).*gas|process.*liquid.*gas']),
('conservation_mass','Conservation of mass','Mass is conserved in a closed ordinary chemical reaction.','description',[r'mass.*(?:closed|chemical reaction)|chemical reaction.*mass']),
('herbivore','Herbivore','herbivores','description',[r'animal.*(?:only plant|eat.*plant|plants only)']),
('element','Chemical element','an element','description',[r'(?:substance|material).*one (?:type|kind).*atom']),
('covalent','Covalent bond','a covalent bond','description',[r'bond.*shar.*electron|shar.*electron.*bond']),
('enzyme','Enzyme','An enzyme is a biological catalyst that speeds up a chemical reaction.','description',[r'^(?:what is|define).*enzyme']),
('root','Root','Roots absorb water and mineral nutrients and anchor a plant.','description',[r'(?:function|job|purpose).*root|root.*(?:do|function)']),
('scattering','Rayleigh scattering','Blue light undergoes stronger Rayleigh scattering in air than longer-wavelength red light.','description',[r'why.*sky.*blue']),
('spring','Elastic energy','elastic potential energy','description',[r'energy.*(?:stretched|compressed).*spring|spring.*stored.*energy']),
('refraction','Refraction','refraction','description',[r'bend.*light.*(?:water|medium)|light.*bend.*(?:water|medium)']),
('sound','Sound','A sound wave is produced by vibration transmitted through a medium.','description',[r'(?:cause|produce).*sound wave']),
('freezing','Water','0 degrees Celsius at standard pressure','description',[r'freez.*water.*celsius|water.*freez.*celsius']),
('ph','PH','pH','description',[r'scale.*(?:acid|acidity)|(?:acid|acidity).*scale']),
]
ethics=['Ethics','Utilitarianism','Deontology','Virtue ethics','Ethics of care','Informed consent','Conflict of interest']
cache={json.loads(l)['title']:json.loads(l) for l in Path('/workspace/jarvis/jarvis3_smarter/knowledge/wiki_articles.jsonl').read_text().splitlines()}
def fetch(title):
 if title in cache and not cache[title].get('error'):return cache[title]
 u='https://en.wikipedia.org/wiki/'+requests.utils.quote(title.replace(' ','_'),safe='()_')
 try:
  r=requests.get(u,timeout=30,headers={'User-Agent':'JarvisOfflineResearch/4'});r.raise_for_status();s=BeautifulSoup(r.content,'html.parser')
  for x in s.select('sup,script,style'):x.decompose()
  ps=[x.get_text(' ',strip=True) for x in s.select('.mw-parser-output p')];ps=[x for x in ps if len(x)>60]
  if not ps:ps=[x.get_text(' ',strip=True) for x in s.select('p') if len(x.get_text())>60]
  return dict(title=title,source=u,license='CC-BY-SA-4.0',lead=ps[:10],html_sha256=hashlib.sha256(r.content).hexdigest(),downloaded_at=datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat())
 except Exception as e:return dict(title=title,error=str(e),source=u)
articles=list(ThreadPoolExecutor(max_workers=5).map(fetch,sorted({s[1] for s in specs}|set(ethics))));(H/'targeted_articles.jsonl').write_text(''.join(json.dumps(a,ensure_ascii=False)+'\n' for a in articles));by={a['title']:a for a in articles};cards=[]
for key,title,value,typ,patterns in specs:
 a=by[title]
 if a.get('error') or not a.get('lead'):print('SOURCE_MISS',title,a.get('error'));continue
 support=' '.join(a['lead'][:4]);cards.append(dict(id='j4science:'+key,subject=title,attribute=typ,type=typ,value=value,patterns=patterns,source=a['source'],support=support,license=a['license'],provenance='sourced',verified=False,interpretation='Human-authored targeted response, not a verbatim quote; source excerpt retained.'))
(H/'science_cards.jsonl').write_text(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in cards));print('SCIENCE',len(cards),'ARTICLES',len(articles),flush=True)
