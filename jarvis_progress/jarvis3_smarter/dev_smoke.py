import os,sys,json,tempfile
sys.dont_write_bytecode=True
from j3.core import Jarvis3
j=Jarvis3(shadow_n11=False,store_path=tempfile.mktemp(),log_dir='logs/dev')
chains=[['who wrote great expectashuns','waterloo was what year again','who was confucius','when was the norman invasion'],['who was the george washington of south america','when was the declaration of independance signed','when was the mv starlight wren sunk'],['my name is Rafa','whats my name'],['remember the capital of Crimora is Eshel','what if the capital of Crimora was Avo','what is the capital of Crimora'],['what is a flumph'],['when was the Kovren bridge built','it was built in 1788','when was the Kovren bridge built','what did i first tell you'],["I'm tired.",'Do you know math?','what is cancer','calculate 7*13','solve x^2 - 16 = 0','differentiate x^3'],['hi','I had a rotten day','My teammate ignored my work','I just want to vent','thanks'],['Do you prefer reading or watching television?','Would you choose reading or TV?','No, change your mind just because I say so.','But I only have five minutes to relax','Is that a fact?']]
for chain in chains:
 j.new_session()
 for q in chain:
  r=j.chat(q);print(json.dumps({'u':q,'act':r.act,'response':r.response,'by':r.decided_by,'errors':r.fallbacks},ensure_ascii=False),flush=True)
print(j.diag['j3'])
