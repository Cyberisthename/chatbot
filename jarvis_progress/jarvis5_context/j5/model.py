"""Local fitted classifier. Only trusted, locally produced artifact is loaded."""
from pathlib import Path
import joblib
from .acts import features
H=Path(__file__).resolve().parent.parent
class LocalIntent:
 def __init__(self):self.pipeline=joblib.load(H/'models/context_intent.joblib')
 def predict(self,text,expected,previous_act,previous):
  probs=self.pipeline.predict_proba([features(text,expected,previous_act,previous)])[0];classes=self.pipeline.classes_;order=probs.argsort()[::-1][:3]
  return {'label':str(classes[order[0]]),'confidence':float(probs[order[0]]),'top3':[{'label':str(classes[i]),'probability':float(probs[i])} for i in order]}
