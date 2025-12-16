
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import re
import logging

# ------------------------
# Logging
# ------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ------------------------
# Load Model
# ------------------------
MODEL_PATH = "/content/SentimentAnalyzerAI/models/logreg_tfidf.joblib"

try:
    model, vectorizer = joblib.load(MODEL_PATH)
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error("Failed to load model")
    raise e

# ------------------------
# FastAPI App
# ------------------------
app = FastAPI(title="SentimentAnalyzerAI")

# ------------------------
# Input Schema
# ------------------------
class TextInput(BaseModel):
    text: str

# ------------------------
# Utils
# ------------------------
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text.strip()

# ------------------------
# Routes
# ------------------------
@app.get("/")
async def root():
    return {"message": "SentimentAnalyzerAI API is running"}

@app.post("/predict")
async def predict_sentiment(payload: TextInput):
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    cleaned = clean_text(payload.text)
    vec = vectorizer.transform([cleaned])
    probs = model.predict_proba(vec)[0]
    sentiment = "positive" if probs[1] > 0.5 else "negative"
    confidence = round(float(max(probs)), 3)
    return {"sentiment": sentiment, "confidence": confidence}
