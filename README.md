# REEWEU (ReviewGuard) — AI Fake Review Detector

An AI web app that tells online stores and shoppers whether a product review is **genuine, fake or suspicious**, and explains why in plain English.

Paste a single review, or give it a product link: it pulls the reviews from the page and checks each one in seconds.

## Features

- **3-class detection:** GENUINE / FAKE / SUSPICIOUS, with a confidence score
- **Machine-learning model:** TF-IDF (1–2 word n-grams) + Random Forest (200 trees), trained on labelled Amazon reviews (85%+ accuracy)
- **Rule-based red flags:** catches generic praise, urgency language and bot-style phrases
- **LLM explanations:** Groq (Llama 3.1 8B) explains *why* a review was flagged and gives tips
- **Product-link analysis:** a site-agnostic scraper reads schema.org review data or review blocks from a product page; if a site blocks scraping, you can paste reviews instead
- **Records:** full create / read / update / delete history of analysed reviews in MongoDB
- **Dashboard:** Chart.js charts of fake rate and model accuracy
- **Fails gracefully:** if MongoDB or the Groq key is missing, analysis still runs (results just aren't saved or explained)

## How it works

1. **Clean** the text: lowercase, strip HTML and symbols, remove stop-words, stem (NLTK).
2. **Vectorise** with TF-IDF: informative words get more weight than common ones.
3. **Classify** with a Random Forest (an ensemble of decision trees votes on the label).
4. **Flag patterns** with rules for typical fake-review phrases.
5. **Explain**: the Groq LLM turns the prediction and flags into a short human-readable explanation.
6. **Store** everything in MongoDB for history and the dashboard.

## Tech stack

| Layer | Tools |
|-------|-------|
| Backend | Python, Flask, Gunicorn |
| ML / NLP | scikit-learn, NLTK |
| LLM | Groq API (Llama 3.1 8B Instant) |
| Database | MongoDB (PyMongo) |
| Frontend | Jinja2 templates, Chart.js |
| Deploy | Render (`render.yaml`) |

## Run it locally

```bash
git clone https://github.com/aliyanahmedd/REEWEU.git
cd REEWEU
pip install -r requirements.txt
python -m nltk.downloader stopwords
cp .env.example .env          # add GROQ_API_KEY (free at console.groq.com) and MONGO_URI
```

**Dataset:** download the *Amazon Fake Reviews* dataset from Kaggle and save it as `data/reviews.csv` (it needs a text column and a label column).

```bash
python model/train_model.py   # train once and save the model files
python app.py                 # opens http://localhost:5000
```

MongoDB defaults to `mongodb://localhost:27017/` (database `reviewguard_db` is created automatically).

## Project structure

```
app.py             # Flask routes, ML inference, rule-based indicators
groq_helper.py     # Groq LLM explanations and tips
scraper.py         # best-effort review scraper for product links
model/             # training script and saved model files
templates/         # Jinja2 pages (analyse, link analysis, records, dashboard)
static/            # CSS and logo
render.yaml        # Render deployment config
```

---

Built by **Aliyan Ahmed**, Full-Stack AI Developer · [GitHub](https://github.com/aliyanahmedd)
