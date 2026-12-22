"""Held-out set written BEFORE the dev-failure fixes (frozen by hash; not used for tuning)."""
import json
A, AB, CL, CH = ["answer"], ["abstain"], ["clarify"], ["chitchat"]
S = [
 ("H01", [("sup", "chitchat", CH, []), ("who was the author of wuthering heights", "fact", A, ["Emily"]),
          ("and jane eyre?", "followup/ellipsis", A, ["Charlotte"]), ("are those two by the same writer", "followup/multihop", A + CL, ["no", "different"])]),
 ("H02", [("whos the guy that wrote war and peace", "fact", A, ["Tolstoy"]), ("what else did he write", "followup/reference", ["abstain", "answer"], []),
          ("what's the capital of poseidonis", "missing/distractor", AB, []), ("what is the capital of atlantis", "fact", A, ["Poseidonis"])]),
 ("H03", [("whats a corpuscle", "science/definition", A, ["cells", "particle"]), ("define gravity", "science/definition", A, ["force", "attraction", "solemn"]),
          ("what does supernova mean", "science/definition", A, ["star"]), ("how far away is the moon", "science/missing", AB, []),
          ("what causes earthquakes", "science/missing", AB, [])]),
 ("H04", [("which was higher in chat_rag, retrieval or cad accuracy", "multihop/compare", A, ["retrieval"]),
          ("by how much", "followup/multihop", A + CL + AB, ["0.534"]),
          ("did the same person write the iliad and the odyssey", "multihop/same_author", A, ["Homer", "yes"]),
          ("what did mark twain write", "multihop/works_by", A, ["Huckleberry", "Tom Sawyer"])]),
 ("H05", [("who invnted the marlowe algoritm", "misspelling", A, ["Navarro"]), ("wats the capitl of france", "misspelling", A, ["Paris"]),
          ("hw many moons does nexora-4 hav", "misspelling", A, ["seven"]), ("who wrote moby dik", "misspelling", A, ["Melville"])]),
 ("H06", [("tell me something funny", "joke", CH, []), ("can dogs fly", "stupid", AB + CH, []), ("what is 12 divided by 4", "arithmetic", A, ["3"]),
          ("zxcv bnm", "nonsense", CH + AB, []), ("who is the president of zorblax", "missing", AB, [])]),
 ("H07", [("who wrote that", "missing/reference", CL, []), ("who wrote dracula", "fact", A, ["Stoker"]), ("is he the one who wrote hamlet too?", "followup/multihop", A + CL, ["no", "different"]),
          ("who is the ceo of helixwind", "fact", A, ["Priya Dunn"])]),
]
rows = []
for sid, turns in S:
    for i, (u, cat, acts, gold) in enumerate(turns, 1):
        rows.append({"id": f"{sid}_t{i}", "session": sid, "turn": i, "utterance": u, "category": cat, "ok_acts": acts, "gold_any": gold})
with open("heldout.jsonl", "w") as fh:
    for r in rows:
        fh.write(json.dumps(r) + "\n")
print(len(rows))
