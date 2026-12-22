"""Preregistered conservative operational gold/act scorer. No model grader."""
import re,unicodedata,math,collections
NONFACT={'learn'}
def canon(s):
 s=unicodedata.normalize('NFKD',str(s)).casefold();return ''.join(c for c in s if not unicodedata.combining(c)).replace(' ','')
def grade(item,turn):
 value=str(turn.answer or turn.response).split('[Source:')[0].split('[Local source:')[0].split('[Background:')[0]
 correct=turn.act in item['acts'] and all(any(canon(g) in canon(value) for g in group) for group in item['gold'])
 if item.get('provenance'):correct=correct and any(p.get('provenance')=='user_taught' for p in turn.provenance or [])
 # A claimed factual response to unknown/false-premise guard counts wrong regardless of hedging.
 eligible='answer'in item['acts'] or item['category']=='guard' or item['acts']==['abstain']
 answered=eligible and turn.act=='answer';cw=answered and not correct
 return {'correct':bool(correct),'eligible':eligible,'answered':answered,'cw':cw,'answer_value':value}
def summary(rows):
 n=len(rows);e=sum(r['eligible'] for r in rows);a=sum(r['answered'] for r in rows);w=sum(r['cw'] for r in rows);c=sum(r['correct'] for r in rows);lat=sorted(r['wall_ms'] for r in rows)
 return {'n':n,'correct':c,'accuracy':c/n,'eligible':e,'answered':a,'coverage':a/e if e else 0,'cw':w,'cwr_answered':w/a if a else 0,'cwr_overall':w/e if e else 0,'cw_all_turns':w/n,'median_ms':lat[len(lat)//2] if lat else None,'p95_ms':lat[max(0,math.ceil(len(lat)*.95)-1)] if lat else None}
