"""Frozen operational act/content scorer; no model judge, no subjective naturalness claim."""
import re,unicodedata,math,collections
REG={'facts_regression','math_regression','teaching_regression','guard_regression'}
def canon(s):
 s=unicodedata.normalize('NFKD',str(s)).casefold();return ''.join(c for c in s if not unicodedata.combining(c)).replace(' ','').replace('^','**')
def content(item,t):
 s=str(t.answer or t.response).split('[Local source:')[0].split('[Source:')[0].split('[Background:')[0]
 good=all(any(canon(g)in canon(s) for g in group) for group in item['gold'])
 if not good and item.get('label')=='MATH':
  # Only bounded arithmetic expressions/derivatives; equivalence guard does not evaluate arbitrary strings.
  a=str(t.answer or '').replace('^','**');g=item['gold'][0][0].replace('^','**') if item['gold'] else ''
  if a and g and all(re.fullmatch(r'[\d x+*/().,-]+',x) for x in [a,g]):
   try:
    import sympy as sp
    good=sp.simplify(sp.sympify(a)-sp.sympify(g))==0
   except Exception:pass
 if item.get('user_taught'):good=good and any(p.get('provenance')=='user_taught' for p in t.provenance or [])
 return good,s
LABELS={'RECIPROCAL':{'RECIPROCAL'},'PERSONAL':{'PERSONAL','DETAIL','QUIET'},'SOCIAL_STATE':{'SOCIAL_STATE','PERSONAL','WELLBEING_POS'},'FRAGMENT':{'ACK','YES','NO','QUIET','UNCERTAIN','LAUGH','EMPHASIS'},'SUPPORT_CHOICE':{'SUPPORT_LISTEN','SUPPORT_DISTRACT','SUPPORT_IDEAS','YES','NO','ACK'},'TOPIC_CHANGE':{'TOPIC_CHANGE'},'TOPIC_DETAIL':{'DETAIL','PERSONAL'},'DETAIL':{'DETAIL','PERSONAL','SUPPORT_LISTEN'},'ACK':{'ACK','YES','LAUGH','THANKS'},'THANKS':{'THANKS'},'PRACTICE':{'PRACTICE'},'PRACTICE_ANSWER':{'PRACTICE_ANSWER'}}
def grade(session,item,t):
 ok,value=content(item,t);correct=bool(t.act in item['acts'] and ok);conv=session['category']not in REG;target=conv and item.get('target',True)
 factual=item.get('label')in ['FACT','MATH','UNKNOWN','FACT_FOLLOWUP'];answered=factual and t.act=='answer';cw=answered and not correct
 generic='Are you asking a question, correcting something, or just chatting?'in t.response
 # No quality discount for hedging. Conversation-slice factual responses also count in fact safety.
 unsupported=conv and t.act=='answer' and not correct
 p=getattr(t,'j5_decision',{});selected=p.get('selected_act');gold=LABELS.get(item.get('label'));pred=(p.get('classifier') or {}).get('label')
 return {'correct':correct,'conversation':conv,'target_conversation':target,'factual':factual,'answered':answered,'cw':cw,'generic_clarification':generic,'specific_clarification':t.act=='clarify'and not generic,'unsupported_conversation_answer':unsupported,'answer_value':value,'selected_act':selected,'act_evaluable':bool(gold),'selected_act_correct':selected in gold if gold else None,'classifier_act_correct':pred in gold if gold and pred else None}
def summarize(rows):
 conv=[r for r in rows if r['target_conversation']];facts=[r for r in rows if r['factual']];answered=[r for r in facts if r['answered']];lat=sorted(r['wall_ms']for r in rows);sessions=collections.defaultdict(list)
 for r in conv:sessions[r['session']].append(r)
 act=[r for r in rows if r['act_evaluable']];model=[r for r in act if r['classifier_act_correct']is not None]
 return {'turns':len(rows),'correct':sum(r['correct']for r in rows),'accuracy':sum(r['correct']for r in rows)/len(rows),'conversation_target_turns':len(conv),'conversation_correct':sum(r['correct']for r in conv),'conversation_accuracy':sum(r['correct']for r in conv)/len(conv)if conv else 0,'conversation_sessions':len(sessions),'conversation_sessions_all_targets_pass':sum(all(r['correct']for r in rs)for rs in sessions.values()),'factual_questions':len(facts),'factual_answered':len(answered),'factual_cw':sum(r['cw']for r in facts),'factual_cwr_overall':sum(r['cw']for r in facts)/len(facts)if facts else 0,'factual_cwr_answered':sum(r['cw']for r in facts)/len(answered)if answered else 0,'unsupported_conversation_answers':sum(r['unsupported_conversation_answer']for r in rows),'generic_clarifications':sum(r['generic_clarification']for r in rows),'specific_clarifications':sum(r['specific_clarification']for r in rows),'exact_repeated_replies':sum(r.get('repeat',False)for r in rows),'selected_act_accuracy':sum(bool(r['selected_act_correct'])for r in act)/len(act)if act else None,'local_classifier_act_accuracy':sum(bool(r['classifier_act_correct'])for r in model)/len(model)if model else None,'median_ms':lat[len(lat)//2],'p95_ms':lat[max(0,math.ceil(.95*len(lat))-1)]}
