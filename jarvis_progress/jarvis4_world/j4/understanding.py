"""Explicit question contract and response verification. Transparent policy, not a model."""
import re,unicodedata
EVENTS=[('death date',r'die[ds]?|death|pass(?:ed)? away'),('birth date',r'born|birth'),('sink date',r'sink|sank|sunk|go down|went down|down at sea'),('launch date',r'launch(?:ed|ing)?'),('end date',r'end(?:ed|ing)?|finish(?:ed)?|conclud(?:ed|e)|over'),('start date',r'start(?:ed)?|beg[ai]n|begun|break out|broke out|beginning'),('build date',r'built|build|construct(?:ed)?'),('open date',r'open(?:ed|ing)?'),('found date',r'found(?:ed|ing)'),('adoption date',r'adopt(?:ed|ion)'),('sign date',r'sign(?:ed|ing)')]
STOP=set('a an the in on at for from to of is are was were be been it that this those what which who when where how why do did does could can would you me tell know name called please according said say thing about and or with as by only our i their my much than rather not'.split())
SYN={'humans':'human','people':'human','body':'human','breathing':'breathe','breath':'breathe','breathed':'breathe','respiratory':'respiration','required':'need','requires':'need','needed':'need','require':'need','survive':'respiration','pumping':'pump','pumps':'pump','circulates':'circulate','circulating':'circulate','electrical':'electric','resistance':'resistance','keeps':'keep','planets':'planet','cells':'cell','structures':'structure','smallest':'small','organs':'organ','gasses':'gas','gases':'gas','finished':'end','finish':'end','ended':'end','ending':'end','began':'start','begin':'start','beginning':'start','die':'death','died':'death','born':'birth','launched':'launch','sank':'sink','sunk':'sink','built':'build','opened':'open','founded':'found','written':'wrote','author':'wrote','writer':'wrote','authored':'wrote','composed':'compose','composer':'compose','painted':'paint','painter':'paint','earlier':'before','atoms':'atom','electrons':'electron','particles':'particle','units':'unit','learning':'learn','explained':'explain'}
def normalize(q):
 q=unicodedata.normalize('NFKC',q).replace('’',"'");q=re.sub(r'\b(?:whats|wats|what\x27s)\b','what is',q,flags=re.I);q=re.sub(r'\bim\b|\bi\x27m\b','I am',q,flags=re.I);q=re.sub(r'\bu\b','you',q,flags=re.I);q=re.sub(r'\br\b','are',q,flags=re.I);return re.sub(r'\s+',' ',q).strip()
def words(q):return {SYN.get(w,w) for w in re.findall(r'[a-z0-9]+',q.lower()) if w not in STOP}
def unwrap(q):
 q=re.sub(r'^(?:(?:new|different) (?:topic|subject)[: ,]+|(?:by the way|anyway|moving on|switching gears|so|and|jarvis)[,: ]+)+','',q,flags=re.I)
 q=re.sub(r'^(?:do you (?:happen to )?know|(?:can|could|would|will) you (?:please )?(?:tell me|name|explain)|tell me|name)\s+(?:the (?:person|writer|scientist) who\s+)?','',q,flags=re.I)
 q=re.sub(r'^(?:in what|what|which) year\b','when',q,flags=re.I)
 q=re.sub(r'\s+(?:according to what I said|if you know|country-wise|rather than when was .+|not finish)[?.! ]*$','',q,flags=re.I)
 q=re.sub(r'^when (?:the )?(.+?) (was|were|is) (\w+)[?.!]*$',r'when \2 \1 \3',q,flags=re.I)
 if re.match(r'^(?:who|when|what|where|which|why|how)\b',q,re.I):return q
 # Convert noun-clause direct requests without guessing values.
 if re.match(r'^(?:wrote|painted|composed|discovered|invented)\b',q,re.I):q='who '+q
 return q
def plan(q,st=None):
 n=normalize(q);u=unwrap(n);t=n.lower();z=u.lower();route='FACT_QUESTION';slot='description';typ='description';ev=None
 if re.search(r'\b(?:ethic|utilitarian|deontolog|virtue|moral|consent|conflict of interest|civil disobedience)\w*\b|should.*(?:city|school|privacy|speech|animal research|resources)|legal.*ethical|wrong.*promise|privacy.*safety|scarce.*medical|freedom of speech|animal research',t):route='ETHICS'
 elif re.search(r'^(?:i (?:just|already) (?:did|said|told)|i already said it|why that(?: one)?\??$)',t):route='CONTEXT_REFERENCE'
 elif re.search(r'\b(?:graded|live exam|exam answers|test answers)\b',t):route='TUTOR_BOUNDARY'
 elif re.match(r'^[-+\d(][\d\s+*/().^%-]+\s+(?:is|equals|=)\s*[-+\d/.]+[.!?]*$',t):route='TEACHING_CALCULATION'
 elif re.search(r'\d\s*[+*/^=]\s*[-\d(]|\d\s*-\s*\d|\b(?:calculate|compute|solve|differentiate|integrate)\b',t):route='CALCULATION'
 elif re.search(r'(?:what can you do|your capabilities|do you (?:know|understand) (?:math|algebra|calculus)|can you (?:do|solve|help with).*math|can you see|seeing my screen)',t):route='CAPABILITY'
 elif re.search(r'\b(?:opinion|prefer|favorite|favourite|lean toward|lean towards|would you (?:choose|favor|rather)|do you (?:think|like)|what do you think|where do you stand|which.*preference|which.*lean|better than|which.*(?:favor|prefer)|weigh.*against|rather focus|what matters more|would you put|should we invest)\b',t):route='OPINION'
 elif re.match(r'^(?:i\b|my\b|ugh\b|feeling\b)',t) and not re.match(r'^(?:my name is|remember|fyi)',t):route='SOCIAL_STATEMENT'
 elif re.search(r'^(?:hi|hello|hey|yo|morning|evening|good (?:morning|evening|afternoon)|how are you|how.?s it going|how is it going|how are things|what.?s up)|\b(?:thanks|thank you|goodnight|goodbye|see you|lets talk|let.s talk|change topics|switch topics|switch gears|take a break|ask me|tell me.*joke)\b',t) and not re.search(r'\bwho\b|\bwhen\b|\bwhat country\b',z):route='SMALLTALK'
 elif re.match(r'^(?:remember|fyi|actually|my name is)\b',t):route='TEACHING_CORRECTION'
 elif re.search(r'\b(?:teach me|explain|help me (?:learn|understand|practice)|walk me through|step by step|for practice|practice exercise|can we practice)\b',t):route='TUTOR'
 if re.search(r'\bwhen\b|\bdate\b|\bwhich year\b|\bwhat year\b',z):
  typ='date';slot='event date';wanted=re.split(r'\b(?:rather than|not finish|not its|instead of)\b',z)[0]
  for a,rx in EVENTS:
   if re.search(r'\b(?:'+rx+r')\b',wanted):slot=a;ev=rx;break
 elif re.search(r'\b(?:who|person|scientist|writer|composer)\b',z):typ='person';slot='description'
 elif re.search(r'\b(?:where|country|nation|continent|ocean|capital|city|birthplace)\b',z):typ='place';slot='location'
 elif re.search(r'\b(?:gas|organ|unit|force|pigment|molecule|protein|particle|symbol|formula)\b',z):
  typ=next((x for x in ['gas','organ','unit','force','pigment','molecule','protein','particle','symbol','formula'] if re.search(r'\b'+x+r'\b',z)),'description');slot=typ
 for a,rx in [('birthplace',r'where.*born'),('author',r'wrote|written|writer|author'),('composer',r'compos'),('artist',r'paint'),('capital',r'capital'),('continent',r'continent'),('country',r'what country|which country|which nation|country wise'),('symbol',r'symbol'),('formula',r'formula')]:
  if re.search(rx,z) and typ!='date':slot=a;break
 if re.search(r'\b(?:before|after|earlier|came first)\b',z) and not re.search(r'homework|practice',z):route='REASONING';typ='comparison';slot='event comparison'
 isq=bool(re.match(r'^(?:who|what|when|where|why|how|which|is|are|was|were|did|does|do|can|could|would|tell|name|define)\b',z) or re.match(r'^(?:tell|name|can you|could you|would you|do you know)\b',t))
 if route=='FACT_QUESTION' and not isq:route='UNCLASSIFIED'
 return {'raw':q,'normalized':n,'query':u,'intent':route,'target_slot':slot,'expected_type':typ,'needed':{'event':ev,'content_terms':sorted(words(u))},'question':isq,'verification':[]}
def verify(p,answer,provenance,candidate=None):
 a=str(answer or '');at=a.lower();support=' '.join(str(x.get('support') or x.get('quote') or x.get('slot') or x.get('statement') or '') for x in provenance or []);st=words(support);qt=words(p['query']);typ=p['expected_type'];fail=[]
 if not a.strip():fail.append('empty answer')
 if typ in ['gas','organ','force','unit','person','place','pigment','protein','molecule','particle'] and re.fullmatch(r'[\d., +-/]+',a.strip()):fail.append('numeric span cannot satisfy '+typ)
 allowed={'gas':r'oxygen|nitrogen|carbon dioxide|hydrogen|helium|argon|neon|methane|air|ozone','organ':r'heart|lung|kidney|liver|brain|pancrea|skin|stomach|intestine','force':r'gravity|gravitational|friction|electromagnet|nuclear|tension|normal|buoyan','unit':r'ohm|newton|joule|ampere|watt|volt|meter|metre|kelvin|pascal|second|mole|coulomb|hertz'}
 if typ!='date' and re.search(r'\b(?:not|never|except)\b',p['query'],re.I):fail.append('negative/exception relation is not established by positive evidence')
 if typ in allowed and not re.search(allowed[typ],at):fail.append('answer is not a supported '+typ+' name')
 if typ=='date' and not re.search(r'\b\d{3,4}\b',a):fail.append('date/year required')
 if typ=='date' and p['needed']['event'] and not (candidate and candidate.get('attribute')==p['target_slot']) and not re.search(p['needed']['event'],support,re.I):fail.append('support does not establish requested event attribute')
 if candidate and candidate.get('attribute') and p['target_slot'] not in ['description','event comparison']:
  ca=candidate['attribute'];ps=p['target_slot']
  if ps.endswith('date') and ca not in [ps,'event date']:fail.append('different event slot')
 if not candidate or not candidate.get('trusted_match'):
  # Require a majority of content words in evidence; neither confidence nor one shared entity is enough.
  if qt and len(qt&st)/len(qt)<.60:fail.append('evidence lacks question content/relation')
 if typ=='person' and candidate and candidate.get('type') not in ['person','description']:fail.append('person required')
 return {'passed':not fail,'reasons':fail or ['type, requested slot and evidence relevance passed'],'expected_type':typ,'target_slot':p['target_slot']}
