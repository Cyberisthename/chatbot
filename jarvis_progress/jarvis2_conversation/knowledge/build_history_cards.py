#!/usr/bin/env python3
"""Extract verified history fact cards. Each card is kept ONLY if its verify regex matches the
public-domain source text on this computer; the matched sentence is stored as the support quote."""
import re, json, hashlib
from pathlib import Path
K = Path(__file__).parent
HR = Path("/workspace/jarvis_model/knowledge/history/raw")
SRC = {
 "W": (K/"sources/pg35461.txt", "A Short History of the World — H. G. Wells (1922), Project Gutenberg #35461"),
 "D": (K/"sources/pg699.txt", "A Child's History of England — Charles Dickens (1851-53), Project Gutenberg #699"),
 "C": (HR/"pg5.txt", "The United States Constitution, Project Gutenberg #5 (local history pack)"),
 "GA": (HR/"pg10657.txt", "\"De Bello Gallico\" — Julius Caesar, Project Gutenberg #10657 (local history pack)"),
 "TH": (HR/"pg7142.txt", "The History of the Peloponnesian War — Thucydides, Project Gutenberg #7142 (local history pack)"),
}
# (id, subject aliases, relation, value, verify regex, source)
# relation: when | who | where | desc | father | son | age | count
C = [
 ("h01", ["fall of granada", "granada fall", "granada"], "when", "1492", r"In 1492, Granada, the last Moslem state in the peninsula, fell", "W"),
 ("h02", ["fall of granada", "granada"], "who", "King Ferdinand of Aragon and Queen Isabella of Castile", r"fell to King Ferdinand of Aragon and his Queen Isabella of Castile", "W"),
 ("h03", ["norman invasion of england", "norman conquest", "battle of hastings", "invasion of england"], "when", "1066", r"In 1066 England was attacked almost simultaneously", "W"),
 ("h04", ["battle of waterloo", "waterloo"], "when", "1815", r"returned to France for one last effort in 1815 and was defeated by the allied British, Belgians and Prussians at Waterloo", "W"),
 ("h05", ["battle of waterloo", "waterloo", "napoleon"], "who_defeated", "the allied British, Belgians and Prussians", r"defeated by the allied British, Belgians and Prussians at Waterloo", "W"),
 ("h06", ["napoleon"], "exiled_to", "Elba", r"He was exiled to Elba", "W"),
 ("h07", ["fall of constantinople", "capture of constantinople", "constantinople fall", "constantinople"], "when", "1453", r"In 1453 the Ottoman Sultan, Muhammad II, took Constantinople", "W"),
 ("h08", ["fall of constantinople", "capture of constantinople", "constantinople"], "who", "the Ottoman Sultan Muhammad II", r"the Ottoman Sultan, Muhammad II, took Constantinople", "W"),
 ("h09", ["states general"], "when", "1789", r"In 1789 the States General", "W"),
 ("h10", ["states general"], "where", "Versailles", r"was called together at Versailles", "W"),
 ("h11", ["storming of the bastille", "bastille"], "who", "the people of Paris", r"The grim-looking prison of the Bastille was stormed by the people of Paris", "W"),
 ("h12", ["declaration of independence"], "when", "1776", r"It was not until the middle of 1776 that the Congress of the insurgent states issued", "W"),
 ("h13", ["martin luther", "luther"], "desc", "an ex-monk who led the attack on the church in Germany (1483-1546)", r"an ex-monk, Martin Luther \(1483-1546\)", "W"),
 ("h14", ["martin luther", "luther"], "born", "1483", r"Martin Luther \(1483-1546\)", "W"),
 ("h15", ["martin luther", "luther"], "died", "1546", r"Martin Luther \(1483-1546\)", "W"),
 ("h16", ["luther wittenberg", "wittenberg disputations", "luther's disputations"], "when", "1517", r"appeared in Wittenberg in 1517", "W"),
 ("h17", ["russian revolution", "bolshevik revolution", "kerensky's government", "kerensky government overthrown", "bolsheviks seize power", "bolsheviks"], "when", "November 7th, 1917", r"on November 7th, 1917, Kerensky’s government was overthrown", "W"),
 ("h18", ["bolsheviks", "bolshevik socialists", "russian revolution", "bolshevik revolution"], "who_led", "Lenin", r"the Bolshevik socialists under Lenin", "W"),
 ("h19", ["lenin"], "desc", "the leader of the Bolsheviks and president of the Russian Government after November 1917", r"The Russian Government under its president, Lenin", "W"),
 ("h20", ["charlemagne", "charles the great"], "began_reign", "768", r"His grandson Charlemagne, who began to reign in 768", "W"),
 ("h21", ["charlemagne", "charles the great"], "grandfather", "Charles Martel", r"This Charles Martel was practically overlord.{0,1200}His grandson Charlemagne", "W"),
 ("h22", ["charles martel"], "grandson", "Charlemagne", r"This Charles Martel was practically overlord.{0,1200}His grandson Charlemagne", "W"),
 ("h23", ["battle of poitiers", "poitiers"], "when", "732", r"the decisive defeat of Poitiers \(732\)", "W"),
 ("h24", ["battle of poitiers", "poitiers"], "who_won", "Charles Martel", r"Charles Martel defeated the Moslems near Poitiers", "W"),
 ("h25", ["augustus", "augustus caesar", "first roman emperor"], "desc", "Augustus Caesar, the first of the Roman emperors (27 B.C.)", r"He became Augustus Cæsar, the first of the Roman emperors \(27 B", "W"),
 ("h26", ["first roman emperor", "first emperor of rome"], "who", "Augustus Caesar", r"He became Augustus Cæsar, the first of the Roman emperors", "W"),
 ("h27", ["battle of zama", "zama"], "when", "202 B.C.", r"at the battle of Zama \(202 B", "W"),
 ("h28", ["hannibal"], "desc", "a young Carthaginian general, one of the most brilliant commanders in history", r"under a young general named Hannibal, one of the most brilliant commanders in the whole of history", "W"),
 ("h29", ["hannibal"], "first_defeat", "the battle of Zama (202 B.C.)", r"Hannibal experienced his first defeat under its walls at the battle of Zama \(202 B", "W"),
 ("h30", ["hammurabi"], "desc", "a great king who consolidated the Babylonian empire (circa 2100 B.C.)", r"It was consolidated by a great king called Hammurabi \(circa 2100 B", "W"),
 ("h31", ["peter the great"], "desc", "the Tsar of Russia (1682-1725) who brought Russia into Western affairs", r"The Tsar Peter the Great \(1682-1725\) brought Russia into the arena of Western affairs", "W"),
 ("h32", ["asoka"], "desc", "an Indian monarch (from 264 B.C.) who sent Buddhist missionaries to Kashmir, Persia, Ceylon and Alexandria", r"Missionaries went from Asoka to Kashmir, to Persia, to Ceylon and Alexandria", "W"),
 ("h33", ["croesus"], "who_conquered", "Cyrus the Persian", r"Cyrus had already distinguished himself by conquering Croesus, the rich king of Lydia", "W"),
 ("h34", ["croesus"], "desc", "the rich king of Lydia in Eastern Asia Minor", r"conquering Croesus, the rich king of Lydia in Eastern Asia Minor", "W"),
 ("h35", ["cambyses"], "father", "Cyrus", r"Cambyses, the son of Cyrus, subjugated Egypt", "W"),
 ("h36", ["cyrus"], "son", "Cambyses", r"Cambyses, the son of Cyrus, subjugated Egypt", "W"),
 ("h37", ["xerxes"], "father", "Darius", r"Darius died soon after the news of his defeat at Marathon reached him, and for four years his son and successor, Xerxes", "W"),
 ("h38", ["darius"], "son", "Xerxes", r"his son and successor, Xerxes", "W"),
 ("h39", ["battle of marathon", "marathon"], "who_lost", "Darius and the Persians", r"Darius died soon after the news of his defeat at Marathon reached him", "W"),
 ("h40", ["pyramids at gizeh", "pyramids of giza", "great pyramids", "pyramids"], "who_built", "Cheops, Chephren and Mycerinus", r"Such were Cheops and Chephren and Mycerinus, who built those vast sepulchral piles, the pyramids at Gizeh", "W"),
 ("h41", ["first steam engine", "steam engine"], "who_invented", "Hero (of Alexandria)", r"Hero who devised the first steam engine", "W"),
 ("h42", ["first star map", "star map", "star catalogue"], "who_made", "Hipparchus", r"Hipparchus who made the first star map and catalogue", "W"),
 ("h43", ["eratosthenes"], "desc", "the Greek scientist who measured the size of the earth to within fifty miles of its true diameter", r"Eratosthenes who measured the size of the earth and came within fifty miles of its true diameter", "W"),
 ("h44", ["socrates"], "death", "he was executed for disturbing people's minds (399 B.C.)", r"In the end Socrates was executed for disturbing people’s minds \(399 B", "W"),
 ("h45", ["pericles"], "desc", "the leader who dominated Athens and rebuilt the city after the Persians burned it", r"Athens was dominated by a man of great vigour and liberality of mind, Pericles, who set himself to rebuild the city", "W"),
 ("h46", ["aristotle"], "pupil", "Alexander (the Great)", r"Aristotle was tutor to Alexander, the king’s son", "W"),
 ("h47", ["alexander the great", "alexander"], "tutor", "Aristotle", r"Aristotle was tutor to Alexander, the king’s son", "W"),
 ("h48", ["alexander the great", "alexander"], "mother", "Olympias", r"his queen Olympias, Alexander’s mother", "W"),
 ("h49", ["christopher columbus", "columbus"], "desc", "a Genoese mariner who had the idea of sailing westward round the world to China", r"a certain Genoese mariner, Christopher Columbus, who conceived the brilliant idea of sailing westward round the world to China", "W"),
 ("h50", ["gautama buddha", "buddha", "siddhattha gautama", "gautama"], "desc", "Siddhattha Gautama, son of an aristocratic family ruling a small district on the Himalayan slopes, who taught in India", r"Siddhattha Gautama was the son of an aristocratic family which ruled a small district on the Himalayan slopes", "W"),
 ("h51", ["constantine the great", "constantine"], "sole_ruler", "324", r"in 324 Constantine the Great, a friend and on his deathbed a baptized convert to Christianity, became sole ruler of the Roman world", "W"),
 ("h52", ["george washington", "washington"], "desc", "the commander-in-chief of the American colonists in the War of Independence", r"George Washington, who like many of the leading colonists of the time had had a military training in the wars against the French, was made commander-in-chief", "W"),
 ("h53", ["abraham lincoln", "lincoln"], "inaugurated", "the fourth of March, 1861", r"on the fourth of March, 1861, Lincoln was inaugurated President", "W"),
 ("h54", ["abraham lincoln", "lincoln"], "elected", "1860", r"The return of Abraham Lincoln as an anti-extension President in 1860", "W"),
 ("h55", ["simon bolivar", "bolivar"], "desc", "the South American general called the George Washington of South America", r"The George Washington of South America was General Bolivar", "W"),
 ("h56", ["william the conqueror", "william the first"], "crowned_where", "Westminster Abbey", r"On Christmas Day, William was crowned in Westminster Abbey, under the title of William the First", "D"),
 ("h57", ["william the conqueror", "william the first"], "crowned_when", "Christmas Day (1066)", r"On Christmas Day, William was crowned in Westminster Abbey", "D"),
 ("h58", ["alfred the great", "king alfred", "alfred"], "age_king", "twenty-three", r"Alfred the Great was a young man, three-and-twenty years of age, when he became king", "D"),
 ("h59", ["alfred the great", "king alfred", "alfred"], "desc", "the 'good Saxon' king of England, famous for the story of the burnt cakes", r"King Alfred, while the Danes sought him far and near, was left alone one day, by the cowherd’s wife, to watch some cakes", "D"),
 ("h60", ["battle of bosworth", "bosworth field", "bosworth"], "who_died", "King Richard the Third", r"King Richard the Third, usurper and murderer, slain at the battle of Bosworth Field", "D"),
 ("h61", ["richard the third", "richard iii"], "death", "he was slain at the battle of Bosworth Field", r"King Richard the Third, usurper and murderer, slain at the battle of Bosworth Field", "D"),
 ("h62", ["canute", "cnut"], "father", "Sweyn", r"The Danes declared Canute, the son of Sweyn, King", "D"),
 ("h63", ["sweyn"], "son", "Canute", r"The Danes declared Canute, the son of Sweyn, King", "D"),
 ("h64", ["thomas a becket", "thomas becket", "becket"], "father", "Gilbert à Becket, a London merchant", r"a worthy merchant of London, named Gilbert à Becket.{0,400}This merchant and this Saracen lady had one son, Thomas à Becket", "D"),
 ("h65", ["spanish armada", "armada", "invincible armada"], "who_attacked", "Drake (he sent eight blazing fire-ships into it)", r"bold Drake sent eight blazing fire-ships right into the midst of it", "D"),
 ("h66", ["francis drake", "drake", "admiral drake"], "desc", "an English admiral and famous navigator who had sailed about the world", r"sent out Admiral Drake \(a famous navigator, who had sailed about the world", "D"),
 ("h67", ["great fire of london", "great fire"], "when", "the third of September, 1666", r"That night was the third of September, one thousand six hundred and sixty-six, and that wind fanned the Great Fire of London", "D"),
 ("h68", ["gunpowder plot"], "who_formed", "Robert Catesby", r"Robert Catesby, a restless Catholic gentleman of an old family, that he formed .{0,120}the Gunpowder Plot", "D"),
 ("h69", ["lady jane grey"], "reign", "ten days", r"After a ten days’ dream of royalty, Lady Jane Grey resigned the Crown", "D"),
 ("h70", ["joan of arc"], "desc", "the French peasant girl called the Maid of Orleans, bought by the Bishop of Beauvais and imprisoned", r"She was bought at last by the Bishop of Beauvais for ten thousand francs.{0,120}Maid of Orleans", "D"),
 ("h71", ["the plague", "black death", "plague"], "deaths", "about one-half of the inhabitants of England are said to have died of it", r"one-half of the inhabitants of England are related to have died of it", "D"),
 ("h72", ["us senate", "senate", "senators", "united states senate"], "count", "two Senators from each State", r"composed of two Senators from each State", "C"),
 ("h73", ["senator's term", "senate term", "senator term", "senators term", "senator"], "term", "six years", r"two Senators from each State, chosen by the legislature thereof, for six Years", "C"),
 ("h74", ["president", "president of the united states", "presidential age"], "min_age", "35 (thirty-five years)", r"attained to the Age of thirty five Years", "C"),
 ("h75", ["gaul", "all gaul"], "count", "three parts (Belgae, Aquitani and Celts/Gauls)", r"All Gaul is divided into three parts", "GA"),
 ("h76", ["peloponnesian war"], "historian", "Thucydides", r"this war of which Thucydides was the historian", "TH"),
 ("h77", ["charles the first", "charles i", "king charles the first"], "death_age", "in the forty-ninth year of his age", r"in the forty-ninth year of his age.{0,200}perished Charles the First", "D"),
 ("h78", ["battle of salamis", "salamis"], "who_won", "the Greek fleet (it destroyed the much larger Persian fleet)", r"The Greek fleet, though not a third the size of the Persian, assailed it in the bay of Salamis and destroyed it", "W"),
 ("h79", ["confucius", "lao tse", "laozi"], "era", "the sixth century B.C. in China", r"Confucius and Lao Tse, who lived in that wonderful century which began the adolescence of mankind, the sixth century B", "W"),
 ("h80", ["muhammad", "mohammed", "the prophet muhammad"], "desc", "a Bedouin leader based in the desert town of Medina, who founded Islam", r"This Muhammad, it appeared, was a Bedouin leader whose headquarters were in the mean little desert town of Medina", "W"),
]
REL_LABEL = {}
def norm_text(p):
    t = Path(p).read_text("utf-8", errors="ignore").replace("\r", "")
    return re.sub(r"\s+", " ", t)
def main():
    texts = {k: norm_text(v[0]) for k, v in SRC.items()}
    kept, dropped = [], []
    for cid, aliases, rel, val, rx, s in C:
        m = re.search(rx, texts[s])
        if not m:
            dropped.append(cid); continue
        T = texts[s]
        st0 = m.start() if m.end() - m.start() < 300 else T.rfind(". ", 0, m.end() - 120) + 2
        a = T.rfind(". ", 0, st0) + 2
        if st0 - a > 220:
            a = T.find(" ", st0 - 120) + 1
        mb = re.compile(r"(?<!\b[A-Z])(?<!\bB\.C)(?<!\bA\.D)[.!?](?=\s|$)").search(T, m.end())
        b = min(mb.end() if mb else len(T), m.end() + 200)
        quote = T[a:b].strip()
        if a > 0 and not re.match(r"[A-Z“\"(]", quote): quote = "…" + quote
        kept.append({"id": cid, "subject": aliases[0], "aliases": aliases, "relation": rel, "value": val, "quote": quote,
                     "source": SRC[s][1], "source_file": str(SRC[s][0]), "char_offset": m.start(), "provenance": "extracted_verified"})
    out = K / "history_cards.jsonl"
    with open(out, "w") as fh:
        for c in kept: fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    print("kept", len(kept), "dropped", dropped)
if __name__ == "__main__": main()
