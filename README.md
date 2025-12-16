SentimentAnalyzerAI

Project Name: SentimentAnalyzerAI
Description: An end-to-end Python ML application for sentiment analysis on IMDB movie reviews. Integrates a conversational AI interface for querying predictions and insights, with a FastAPI server exposing the model, and LangChain/LangGraph for chatbot-like interaction.


SentimentAnalyzerAI allows users to:

Predict sentiment of movie reviews (positive/negative/neutral)

Query dataset insights (top words, sentiment distribution)

Get explanations for model predictions

Interact with a chatbot interface using LangChain + LangGraph



Core Libraries:

ML/AI: pandas, NumPy, scikit-learn (Logistic Regression), TensorFlow/PyTorch (LSTM), NLTK/spaCy, transformers

Conversational AI: LangChain, LangGraph

API: FastAPI, Uvicorn

Visualization: Matplotlib, Seaborn, WordCloud

Others: pydantic, joblib, pytest, logging


Dataset

Source: IMDB Movie Reviews

Size: 50k reviews (subsampled to 10k for speed)

Preprocessing:

Remove HTML tags & punctuation

Tokenization, stopwords removal

TF-IDF vectorization / BERT embeddings

Project Structure
SentimentAnalyzerAI/
│
├─ data/                  # Dataset or instructions to download
├─ notebooks/
│   └─ notebook.ipynb     # EDA, preprocessing, model training, evaluation
├─ src/
│   ├─ api/
│   │   └─ app.py         # FastAPI server
│   ├─ chatbot/
│   │   └─ chat.py        # LangChain / LangGraph chatbot script
│   └─ models/            # Saved models (joblib/pickle)
├─ requirements.txt
├─ README.md
└─ screenshots/           # Optional

Setup Instructions

Clone the repo:

git clone https://github.com/<your-username>/SentimentAnalyzerAI-Assessment.git
cd SentimentAnalyzerAI-Assessment


Create virtual environment:

python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows


Install dependencies:

pip install -r requirements.txt


Run Jupyter notebook:

jupyter notebook notebooks/notebook.ipynb


Start FastAPI server:

uvicorn src.api.app:app --reload


Run chatbot (CLI / Streamlit):

python src.chatbot/chat.py
# or
streamlit run src.chatbot/app.py

ML Pipeline

Models Trained:

Logistic Regression (TF-IDF)

Advanced Model: LSTM / BERT embeddings

Dataset Split: 80% train / 20% test

Model Saving: joblib/pickle

Sample Code (Logistic Regression):

from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)
joblib.dump(model, "src/models/logreg_model.pkl")
joblib.dump(vectorizer, "src/models/vectorizer.pkl")

Model Evaluation
Model	Accuracy	Precision	Recall	F1-score
Logistic Regression	0.85	0.86	0.84	0.85
LSTM / BERT	0.90	0.91	0.89	0.90

Confusion matrix, ROC curve plotted in notebook

Comparison shows LSTM/BERT outperforming Logistic Regression

FastAPI Server

Endpoints:

POST /predict: Input text → sentiment + confidence

GET /metrics: Model evaluation metrics

Pydantic Request Example:

from pydantic import BaseModel

class ReviewRequest(BaseModel):
    text: str


Sample cURL request:

curl -X POST http://localhost:8000/predict \
-H "Content-Type: application/json" \
-d '{"text": "Great movie!"}'

LangChain / LangGraph Chatbot

Integrated a lightweight LLM (DistilBERT / GPT4All)

Workflow nodes:

Intent classification

Sentiment prediction

Dataset insights

Model explanation

Collect feedback

CLI / Streamlit usage:

python src.chatbot/chat.py
# type text and get prediction / insights

EDA & Visualizations

Sentiment distribution bar chart

WordClouds for positive / negative reviews

Top words per sentiment (Matplotlib / Seaborn)

Add screenshots in /screenshots folder and reference them here

AI Usage Log
Task	AI Tool	Contribution
LangGraph workflow prototyping	ChatGPT	Generated node structure & conditional edges
FastAPI endpoint boilerplate	Grok	Created /predict & /metrics endpoints
Model explanation text	Claude.ai	Generated human-readable explanation strings
Hyperparameter suggestions	ChatGPT	Suggested TF-IDF max_features, LSTM hidden units
Assumptions & Limitations

Only English movie reviews handled

API returns neutral for ambiguous text

Local LLM used due to no paid API access

Models trained on 10k subsample for speed

Time Spent per Section
Section	Hours
Data preprocessing & EDA	3
Model training (LogReg + LSTM/BERT)	4
FastAPI server	2
LangChain / LangGraph	3
Documentation & testing	2
