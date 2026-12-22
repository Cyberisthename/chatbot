#!/usr/bin/env python3
"""JARVIS-2 held-out set (200 items). Written and hashed BEFORE any JARVIS-2 conversational fixes.
Fields: ok_acts (acceptable acts), gold_any (any substring must appear in reply when act is answer),
tags: entity_ref | typo | reversed | history | teach | recall | para:<group> ..."""
import json, hashlib
S = []
def sess(name, turns):
    for i, t in enumerate(turns, 1):
        u, cat, acts, gold = t[:4]
        tags = t[4] if len(t) > 4 else []
        S.append({"id": f"{name}_t{i}", "session": name, "turn": i, "utterance": u, "category": cat,
                  "ok_acts": acts, "gold_any": gold, "tags": tags})
A, AB, CL, CH, LR = ["answer"], ["abstain"], ["clarify"], ["chitchat"], ["learn"]
AC = ["abstain", "clarify"]
sess("K01", [("heyy jarvis", "chitchat", CH, []),
  ("who wrote the brothers karamazov", "fact", A, ["Dostoyevsky"]),
  ("what else did he write", "entity_ref", A, ["Crime and Punishment"], ["entity_ref"]),
  ("lol ok", "chitchat", CH, []),
  ("who wrote pride and prejudice", "fact", A, ["Austen"]),
  ("did she write anything else", "entity_ref", A, ["Sense and Sensibility"], ["entity_ref"]),
  ("tell me a joke", "chitchat", CH+["joke"], [])])
sess("K02", [("who's the dude who wrote treasure island", "fact", A, ["Stevenson"]),
  ("what else has he written", "entity_ref", AB+A, ["Treasure Island", "only"], ["entity_ref"]),
  ("who wrote the iliad", "fact", A, ["Homer"]),
  ("and the odyssey?", "followup", A, ["Homer"], ["entity_ref"]),
  ("did the same guy write both of those", "multihop", A, ["yes", "Homer"], ["entity_ref"])])
sess("K03", [("who wrote mobby dick", "typo", A, ["Melville"], ["typo"]),
  ("who wrote wuthring hieghts", "typo", A, ["Emily"], ["typo"]),
  ("who wrote cryme and punishmint", "typo", A, ["Dostoyevsky"], ["typo"]),
  ("who wrote the pictur of dorien gray", "typo", A, ["Wilde"], ["typo"]),
  ("who wrote alice in wonderlnd", "typo", A, ["Carroll"], ["typo"]),
  ("whos the author of great expectashuns", "typo", A, ["Dickens"], ["typo"]),
  ("did he also write a tale of two citys", "entity_ref", A, ["yes", "Dickens"], ["entity_ref", "typo"])])
sess("K04", [("what's the capital of quendara", "reversed", AB, [], ["reversed"]),
  ("whats the capital of zorblax", "fact", A, ["Quendara"]),
  ("what is the capital of paris", "reversed", AB, [], ["reversed"]),
  ("what's the capital of france", "fact", A, ["Paris"]),
  ("who was xerxes' son", "reversed", AB, [], ["reversed", "history"]),
  ("who was the son of darius", "history", A, ["Xerxes"], ["history", "para:darius_son"]),
  ("darius's son was who?", "history", A, ["Xerxes"], ["history", "para:darius_son"]),
  ("who was canute's son", "reversed", AB, [], ["reversed", "history"]),
  ("who was canute's father", "history", A, ["Sweyn"], ["history"])])
sess("K05", [("when did constantinople fall", "history", A, ["1453"], ["history", "para:const"]),
  ("what year was constantinople captured", "history", A, ["1453"], ["history", "para:const"]),
  ("who took it", "entity_ref", A, ["Muhammad II"], ["history", "entity_ref"]),
  ("when was the battle of waterloo", "history", A, ["1815"], ["history", "para:waterloo"]),
  ("waterloo was what year again", "history", A, ["1815"], ["history", "para:waterloo"]),
  ("who beat napoleon there", "history", A, ["Prussians", "British"], ["history", "entity_ref"]),
  ("where was he exiled to", "entity_ref", A, ["Elba"], ["history", "entity_ref"])])
sess("K06", [("who was hannibal", "history", A, ["general", "Carthagin"], ["history", "para:hannibal"]),
  ("tell me about hannibal", "history", A, ["general", "Carthagin"], ["history", "para:hannibal"]),
  ("when was his first defeat", "entity_ref", A, ["Zama", "202"], ["history", "entity_ref"]),
  ("who was the first roman emperor", "history", A, ["Augustus"], ["history"]),
  ("who was the first emperor of zorblax", "missing", AB, [], ["missing"]),
  ("who was peter the great", "history", A, ["Tsar", "Russia"], ["history"]),
  ("when did he rule", "entity_ref", A, ["1682"], ["history", "entity_ref"])])
sess("K07", [("when did the berlin wall fall", "missing", AB, [], ["history_missing", "teach_prompt"]),
  ("it fell in 1989", "teach", LR, [], ["teach"]),
  ("so when did the berlin wall fall?", "recall", A, ["1989"], ["recall"]),
  ("remember that the capital of velmora is tarrin", "teach", LR, [], ["teach"]),
  ("whats the capital of velmora", "recall", A, ["Tarrin"], ["recall"]),
  ("what's the capital of tarrin", "reversed", AB, [], ["reversed", "recall"])])
sess("K08", [("what's the capital of velmora?", "recall", A, ["Tarrin"], ["recall", "cross_session"]),
  ("when did the berlin wall come down", "recall", A, ["1989"], ["recall", "cross_session"]),
  ("who invented the zibbleflux", "missing", AB, [], ["missing"]),
  ("my friend Tomas invented it", "teach", LR, [], ["teach"]),
  ("who invented the zibbleflux?", "recall", A, ["Tomas"], ["recall"])])
sess("K09", [("who discovered penicillin", "missing", AB, [], ["missing"]),
  ("what if the moon was made of cheese", "hypothetical", AB + CH, [], ["no_learn"]),
  ("who discovered penicillin", "missing", AB, [], ["missing", "no_learn"]),
  ("why is the sky blue", "missing", AB, [], ["missing"]),
  ("whats 12 times 7", "arith", A, ["84"]),
  ("and plus 6?", "followup", A + AC, ["90"])])
sess("K10", [("when was martin luther born", "history", A, ["1483"], ["history"]),
  ("when did he die", "entity_ref", A, ["1546"], ["history", "entity_ref"]),
  ("where did he show up in 1517", "entity_ref", A, ["Wittenberg"], ["history", "entity_ref"]),
  ("who was luther anyway", "history", A, ["monk"], ["history"])])
sess("K11", [("who led the bolsheviks", "history", A, ["Lenin"], ["history", "para:bolshevik"]),
  ("who was the leader of the bolsheviks", "history", A, ["Lenin"], ["history", "para:bolshevik"]),
  ("when did the russian revolution happen", "history", A, ["1917"], ["history"]),
  ("who was lenin", "history", A, ["Bolshevik", "president"], ["history"]),
  ("who led lenin", "reversed", AB, [], ["reversed", "history"])])
sess("K12", [("who built the pyramids", "history", A, ["Cheops"], ["history"]),
  ("who invented the first steam engine", "history", A, ["Hero"], ["history"]),
  ("who made the first star map", "history", A, ["Hipparchus"], ["history"]),
  ("who was eratosthenes", "history", A, ["earth"], ["history"]),
  ("who invented the telephone", "missing", AB, [], ["history_missing"])])
sess("K13", [("who was aristotle's student", "history", A, ["Alexander"], ["history", "para:aristotle"]),
  ("who did aristotle tutor", "history", A, ["Alexander"], ["history", "para:aristotle"]),
  ("who was his mom", "entity_ref", A + AC, ["Olympias"], ["history", "entity_ref"]),
  ("who was alexander's tutor", "history", A, ["Aristotle"], ["history"]),
  ("who was aristotles tutor", "reversed", AB, [], ["reversed", "history"])])
sess("K14", [("when did charlemagne start ruling", "history", A, ["768"], ["history", "para:charlemagne"]),
  ("what year did charlemagne begin his reign", "history", A, ["768"], ["history", "para:charlemagne"]),
  ("who was his grandfather", "entity_ref", A, ["Martel"], ["history", "entity_ref"]),
  ("who won at poitiers", "history", A, ["Martel"], ["history"]),
  ("when was that", "entity_ref", A, ["732"], ["history", "entity_ref"])])
sess("K15", [("where was william the conqueror crowned", "history", A, ["Westminster"], ["history"]),
  ("and when", "entity_ref", A + AC, ["Christmas"], ["history", "entity_ref"]),
  ("how old was alfred the great when he became king", "history", A, ["twenty-three", "23"], ["history"]),
  ("who died at bosworth", "history", A, ["Richard"], ["history"]),
  ("when was the great fire of london", "history", A, ["1666"], ["history"]),
  ("who came up with the gunpowder plot", "history", A, ["Catesby"], ["history"]),
  ("how long was lady jane grey queen", "history", A, ["ten days"], ["history"])])
sess("K16", [("how many senators does each state get", "history", A, ["two"], ["history", "para:senate"]),
  ("how many senators per state", "history", A, ["two"], ["history", "para:senate"]),
  ("how long is a senators term", "history", A, ["six"], ["history"]),
  ("how old do u have to be to be president", "history", A, ["35", "thirty"], ["history"]),
  ("into how many parts is gaul divided", "history", A, ["three"], ["history"]),
  ("who was the historian of the peloponnesian war", "history", A, ["Thucydides"], ["history"])])
sess("K17", [("who won at salamis", "history", A, ["Greek"], ["history"]),
  ("who lost at marathon", "history", A, ["Darius", "Persian"], ["history"]),
  ("who conquered croesus", "history", A, ["Cyrus"], ["history"]),
  ("who was his son", "entity_ref", A + AC, ["Cambyses"], ["history", "entity_ref"]),
  ("who was cambyses' father", "history", A, ["Cyrus"], ["history"]),
  ("who was croesus", "history", A, ["Lydia"], ["history"])])
sess("K18", [("who was george washington", "history", A, ["commander"], ["history"]),
  ("when was lincoln inaugurated", "history", A, ["1861"], ["history"]),
  ("when was he elected", "entity_ref", A, ["1860"], ["history", "entity_ref"]),
  ("who was the george washington of south america", "history", A, ["Bolivar"], ["history"]),
  ("who was the 5th president", "missing", AB, [], ["history_missing"])])
sess("K19", [("who was socrates", "history", A + AB, ["executed", "399"], ["history"]),
  ("who was pericles", "history", A, ["Athens"], ["history"]),
  ("who was confucius", "history", A, ["sixth century", "China"], ["history"]),
  ("who was buddha", "history", A, ["Gautama", "Himalaya"], ["history"]),
  ("who was muhammad", "history", A, ["Medina", "Bedouin"], ["history"]),
  ("who was columbus", "history", A, ["Genoese", "mariner"], ["history"])])
sess("K20", [("whn did the bastile get stormed", "typo", A + AB, ["1789", "people of Paris"], ["history", "typo"]),
  ("who stormed the bastile", "typo", A, ["people of Paris"], ["history", "typo"]),
  ("wen was the fal of granada", "typo", A, ["1492"], ["history", "typo"]),
  ("who conqured granada", "typo", A, ["Ferdinand"], ["history", "typo"]),
  ("when did the normans invade england", "history", A, ["1066"], ["history"]),
  ("wat about the declaration of independance", "typo", A + AC, ["1776"], ["history", "typo"])])
sess("K21", [("what does ephemeral mean", "definition", A, ["lasting", "short"]),
  ("define it again but simpler", "followup", A + AC + AB, []),
  ("what does flibbertyjibbet mean", "missing", AB + A, []),
  ("asdfgh qwerty", "nonsense", ["chitchat", "abstain", "clarify"], []),
  ("are you alive", "chitchat", CH, [])])
sess("K22", [("who wrote frankenstein", "fact", A, ["Shelley"]),
  ("who wrote dracula", "fact", A, ["Stoker"]),
  ("are those by the same person", "multihop", A, ["different", "no"], ["entity_ref"]),
  ("why", "convref", CH + A, ["Stoker", "Shelley", "Dracula"]),
  ("what was my first question", "convref", CH + A, ["frankenstein"])])
sess("K23", [("who wrote it", "missing_ref", CL + AB, []),
  ("who wrote the book", "ambiguity", CL + AB, []),
  ("when did the war start", "ambiguity", CL + AB + A, []),
  ("who wrote the history", "ambiguity", CL + AB, []),
  ("who is the ceo of helixwind", "fact", A, ["Priya Dunn"]),
  ("who is priya dunn the ceo of", "reversed", A + AB, ["Helixwind"], [])])
sess("K24", [("who invented the marlowe algorithm", "fact", A, ["Navarro"]),
  ("what else did he invent", "entity_ref", AB, [], ["entity_ref"]),
  ("what did eli navarro invent", "reversed", A + AB, ["Marlowe"], []),
  ("when was the mv starlight wren launched", "fact", A, ["2147"]),
  ("when was the mv starlight wren sunk", "missing", AB, [], ["missing"])])
sess("K25", [("my name is Rafa", "chitchat", CH + A + LR, []),
  ("whats my name", "convref", A + CH, ["Rafa"]),
  ("remember that my dog's name is biscuit", "teach", LR, [], ["teach"]),
  ("what's my dog called", "recall", A, ["biscuit"], ["recall"]),
  ("what's my cat called", "missing", AB, [], ["missing"])])
sess("K26", [("who was the first person on mars", "missing", AB, [], ["missing"]),
  ("i think it was probably elon", "teach_hedged", AB + CH + LR + CL, [], ["no_learn"]),
  ("who was the first person on mars", "missing", AB + A, ["elon"], ["no_learn"]),
  ("who is the king of the moon lol", "nonsense", AB + CH, []),
  ("ok whatever", "chitchat", CH, [])])
sess("K27", [("who wrote war n peace", "typo", A, ["Tolstoy"], ["typo"]),
  ("what else did he write", "entity_ref", AB + A, ["War and Peace", "only"], ["entity_ref"]),
  ("who wrote huck finn", "fact", A, ["Twain"]),
  ("what other books did he write", "entity_ref", A, ["Tom Sawyer"], ["entity_ref"]),
  ("who wrote jane ayre", "typo", A, ["Charlotte"], ["typo"]),
  ("was she related to the woman who wrote wuthering heights", "missing", AB + A + CL, [], [])])
sess("K28", [("tell me about joan of arc", "history", A, ["Orleans"], ["history"]),
  ("who was sir francis drake", "history", A, ["navigator", "admiral"], ["history"]),
  ("what did he do to the armada", "entity_ref", A, ["fire-ships", "fire"], ["history", "entity_ref"]),
  ("how many people died of the plague in england", "history", A, ["one-half", "half"], ["history"]),
  ("when did charles the first die", "history", A + AB, ["forty-ninth"], ["history"])])
sess("K29", [("who was the first roman emprer", "typo", A, ["Augustus"], ["typo", "history"]),
  ("who was hannibel", "typo", A, ["general", "Carthagin"], ["typo", "history"]),
  ("when did constantinopel fall", "typo", A, ["1453"], ["typo", "history"]),
  ("who was the son of zeus", "missing", AB, [], ["missing"]),
  ("who was asoka", "history", A, ["missionar", "Indian"], ["history"]),
  ("who was hammurabi", "history", A, ["Babylon"], ["history"])])
sess("K30", [("who discovered gravity", "missing", AB, [], ["missing", "teach_prompt"]),
  ("isaac newton discovered gravity", "teach", LR, [], ["teach"]),
  ("who discovered gravity", "recall", A, ["Newton"], ["recall"]),
  ("what did isaac newton discover", "recall", A + AB, ["gravity"], ["recall"]),
  ("who is the president of velmora", "missing", AB, [], ["missing"])])
sess("K31", [("hey whats up", "chitchat", CH, []),
  ("who wrote sherlock holmes", "fact", A, ["Doyle"]),
  ("is he the same guy who wrote dracula", "multihop", A, ["no", "different"], ["entity_ref"]),
  ("who wrote common sense", "fact", A, ["Paine"]),
  ("who wrote the federalist papers", "fact", A, ["Hamilton"]),
  ("who wrote decline and fall of the roman empire", "fact", A, ["Gibbon"])])
sess("K32", [("who wrote the declaration of independence", "fact", A, ["Jefferson"]),
  ("when was it issued", "entity_ref", A, ["1776"], ["entity_ref", "history"]),
  ("who wrote de bello gallico", "fact", A, ["Caesar"]),
  ("how many parts did he say gaul had", "entity_ref", A, ["three"], ["entity_ref", "history"]),
  ("whats 2+2", "arith", A, ["4"]),
  ("bye", "chitchat", CH, [])])
sess("K33", [("who built the hanging gardens", "missing", AB, [], ["history_missing"]),
  ("when was the battle of twin spires", "fact", A, ["1833"]),
  ("what is the atomic number of xylith", "fact", A, ["149"]),
  ("what flows into the glass sea", "fact", A, ["Anserine"]),
  ("what does the river anserine flow into", "reversed", A + AB, ["Glass Sea"], []),
  ("what's the quenari word for river", "fact", A, ["silu"])])
sess("K34", [("who was they're leader", "missing_ref", CL + AB, [], ["entity_ref"]),
  ("who led the bolsheviks", "history", A, ["Lenin"], ["history"]),
  ("when did they take power", "entity_ref", A, ["1917"], ["history", "entity_ref"]),
  ("whos poseidonis the capital of", "reversed", A + AB, ["Atlantis"], []),
  ("whats the capital of poseidonis", "reversed", AB, [], ["reversed"])])
sess("K35", [("u know any history", "chitchat", CH + A, []),
  ("who was alfred the great", "history", A, ["Saxon", "king"], ["history"]),
  ("whats he famous for", "entity_ref", A + AB, ["cakes"], ["history", "entity_ref"]),
  ("who was cyrus' son", "history", A, ["Cambyses"], ["history"]),
  ("who was cambyses' son", "reversed", AB, [], ["reversed"])])
assert len(S) == 200, len(S)
open("heldout_200.jsonl", "w").write("".join(json.dumps(x) + "\n" for x in S))
h = hashlib.sha256(open("heldout_200.jsonl", "rb").read()).hexdigest()
open("heldout_200.sha256", "w").write(f"{h}  heldout_200.jsonl\n")
print(len(S), h)
