"""Bounded practice arithmetic and short sourced explanations; no graded-work completion."""
import re
from j3.math_engine import answer as math_answer
EXPLANATIONS={
 'speed_velocity':(r'speed.*velocity|velocity.*speed','Speed tells how fast something moves; velocity includes its direction. For example, 5 m/s is speed, while 5 m/s east is velocity. Try identifying which has a direction.','Velocity'),
 'newton':(r'newton.*second law|second law.*newton','1. Identify mass m and acceleration a. 2. The net force is F = m × a. More net force gives more acceleration for the same mass. Try m = 2 kg and a = 3 m/s².','Newton\'s laws of motion'),
 'element_compound':(r'element.*compound','An element contains one kind of atom. A compound contains atoms of different elements chemically bonded in fixed proportions. First identify the atom types, then ask whether they are bonded.','Chemical compound'),
 'bonding':(r'why.*atom.*bond','Atoms form bonds when the resulting arrangement has lower energy. Electrons participate in bonding. A useful first step is to examine the outer electrons; the octet rule is a limited pattern, not a universal law.','Chemical bond'),
 'photosynthesis':(r'how.*photosynthesis|photosynthesis.*(?:work|simple|step)','1. Chlorophyll absorbs light. 2. Plants use light energy to convert carbon dioxide and water into sugars. 3. Oxygen is released. Try naming which inputs supply the carbon and energy.','Photosynthesis'),
 'respiration':(r'respiration.*photosynthesis|photosynthesis.*respiration','Photosynthesis stores light energy in sugars using carbon dioxide and water. Cellular respiration releases usable energy from fuel such as glucose; aerobic respiration uses oxygen. Compare their energy flows rather than treating every step as exact opposites.','Cellular respiration'),
 'mitosis':(r'mitosis.*meiosis','Mitosis normally produces two daughter cells with the same chromosome number. Meiosis involves two divisions and produces haploid cells with half the starting chromosome number. First compare the purpose, then the chromosome count.','Meiosis'),
 'selection':(r'natural selection','Natural selection acts on inherited variation: individuals differ, some differences affect reproduction, and inherited traits can become more frequent across generations. It is not an organism deciding what it needs. Try inventing a population with two inherited traits.','Natural selection'),
 'noun_verb':(r'noun.*verb','A noun names a person, place, thing or idea. A verb expresses an action or state. In “birds fly,” birds is a noun and fly is a verb. Practice by labeling another short sentence.','Part of speech'),
 'their_there':(r'their.*there','Their indicates possession, as in “their bags.” There indicates a place or occurs in “there is.” Try replacing there with a location word to check the sense.','English grammar'),
 'metaphor':(r'metaphor','A metaphor describes one thing as another to suggest a resemblance: “Time is a thief” is figurative, not a literal fact. First identify both things, then ask what quality is being compared.','Metaphor'),
 'runon':(r'run.on','A run-on incorrectly joins independent clauses without suitable punctuation or a conjunction. First locate each complete clause; then separate them with a period, a semicolon, or an appropriate conjunction.','Run-on sentence'),
 'loop':(r'loop.*program|program.*loop','A loop repeats a block of instructions, often while a condition holds or for each item in a sequence. First identify the repeated operation, then the stopping condition. Try tracing a loop for three iterations.','For loop'),
 'list_variable':(r'list.*variable','A variable is a name referring to a value. A list is an ordered collection of values; a variable can refer to a list. They are not competing categories. Try naming a list and tracing how an item is accessed.','Variable (computer science)'),
 'algorithm':(r'algorithm','An algorithm is a finite, well-defined sequence of steps for solving a problem or performing a computation. First state the input, then the steps, then the expected output. A recipe is a useful analogy, not every informal recipe a formal algorithm.','Algorithm'),
 'binary':(r'binary.*(?:number|represent)','Binary is base two and uses the digits 0 and 1. Each place has twice the value of the place to its right. For practice, 101₂ is 1×4 + 0×2 + 1×1 = 5.','Binary number'),
 'american_revolution':(r'why.*american revolution|american revolution.*happen','Colonists contested British taxation and authority, including taxation without parliamentary representation. Political ideas, local self-government and escalating conflict also mattered. First distinguish a long-term grievance from an immediate trigger.','American Revolution'),
 'civilwar':(r'caus.*(?:us|american).*civil war|civil war.*caus','Slavery and disputes over its expansion were central causes of the US Civil War. Secession and the conflict over the Union led to war in 1861. Ask how economic interests and political disputes were linked to slavery rather than treating them as unrelated alternatives.','American Civil War'),
 'industrial':(r'industrial revolution','The Industrial Revolution shifted much production from hand work to machines and factories, with major changes in energy use, transport, labor and cities. Compare one household-produced good with factory production as practice.','Industrial Revolution'),
 'printing':(r'printing press.*important|why.*printing press','Printing presses enabled books and information to be reproduced more efficiently, helping ideas circulate more widely. That did not instantly make everyone literate. Practice tracing one connection between cheaper books and access to knowledge.','Printing press'),
 'derivative':(r'derivative.*(?:measure|mean)|what.*derivative','A derivative measures an instantaneous rate of change, or the slope of a tangent to a curve. First compare average change over an interval, then imagine shortening that interval. Try the local engine with “differentiate x^2”.','Derivative'),
 'zero':(r'divid.*zero','In ordinary arithmetic, dividing a nonzero number by zero is undefined: there is no number that multiplied by zero gives that nonzero number. Also 0/0 does not select a unique value. Use multiplication to check a division claim.','Division by zero'),
 'equation':(r'both sides.*equal|equation.*remain equal','Apply the same valid operation to both sides of an equation, respecting restrictions such as not dividing by zero. Then substitute the proposed solution back into the original equation to check both sides.','Equation'),
 'mass_weight':(r'mass.*weight','Mass measures an object’s matter/inertia; weight is a gravitational force. Near Earth, weight is approximately mass × local gravitational acceleration. First identify whether the question asks kilograms or newtons.','Mass'),
 'balance':(r'chemical equation.*balanc|balanc.*chemical equation','Balance a chemical equation so the number of atoms of each element is the same on both sides, reflecting conservation of mass. Change coefficients, not the formulas of substances. Count each element first.','Chemical equation'),
}
def calculate(q):
 t=q.lower();nums=[float(x) for x in re.findall(r'(?<![\w^])\d+(?:\.\d+)?',t)];result=None;formula=None
 if re.search(r'(?:average )?speed',t) and len(nums)==2 and nums[1]:formula=f'{nums[0]:g}/{nums[1]:g}';result=nums[0]/nums[1];unit='distance units per time unit'
 elif re.search(r'cost|price',t) and re.search(r'one|each|per',t):
  words={'two':2,'three':3,'four':4,'five':5,'six':6,'ten':10};count=next((v for w,v in words.items() if re.search(r'\b'+w+r'\b',t)),None)
  if count and len(nums)==1:formula=f'{nums[0]:g}/{count}';result=nums[0]/count;unit='money units per item'
 elif 'area'in t and 'rectangle'in t and len(nums)==2:formula=f'{nums[0]:g}*{nums[1]:g}';result=nums[0]*nums[1];unit='square length units'
 elif re.search(r'percent|%',t) and len(nums)==2:formula=f'{nums[0]:g}/100*{nums[1]:g}';result=nums[0]/100*nums[1];unit=''
 elif 'acceleration'in t and len(nums)==3 and nums[2]:formula=f'({nums[1]:g}-{nums[0]:g})/{nums[2]:g}';result=(nums[1]-nums[0])/nums[2];unit='speed units per time unit'
 if result is not None:return f'1. Identify the known quantities. 2. Apply the relation: {formula}. 3. Calculate: {result:g} {unit}. Check that the units fit the quantity requested.',str(result),formula
 m=re.search(r'(?:solve|solving)\s+(.+?=\s*[-\d.]+)',q,re.I)
 if m:
  ans=math_answer('solve '+m[1])
  if ans:return f'1. Keep both sides equal by applying the same operation. 2. Solve {m[1]}: {ans}. 3. Substitute back to check. Want a similar practice problem?',ans,m[1]
 m=re.search(r'(\d+/\d+)\s+(?:plus|\+)\s+(\d+/\d+)',t)
 if m:
  ans=math_answer(m[1]+'+'+m[2]);return f'1. Use a common denominator. 2. Add the numerators: {m[1]} + {m[2]} = {ans}. 3. Simplify and check the result.',ans,m[0]
 # Explicit arithmetic in a sentence is supported only if the expression is unambiguous.
 ar=re.search(r'(-?\d+(?:\.\d+)?\s*(?:times|plus|minus|divided by)\s*-?\d+(?:\.\d+)?)',t)
 if ar:
  e=ar[1]
  for a,b in [('times','*'),('plus','+'),('minus','-'),('divided by','/')]:e=e.replace(a,b)
  ans=math_answer(e)
  if ans:return f'Using local arithmetic: {ar[1]} = {ans}. Check by applying the inverse operation.',ans,e
 ans=math_answer(q)
 if ans:return ans,ans,q
 return None
