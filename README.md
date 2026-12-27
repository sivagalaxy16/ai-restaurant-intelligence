# AI-Powered Restaurant Intelligence & Explainable Recommendation System

A Python project that analyzes restaurant listings and customer-review text from a Zomato dataset. It combines exploratory data analysis, review sentiment, rating prediction, value/hidden-gem scoring, preference-based recommendations, restaurant similarity, and a Streamlit dashboard with an optional Groq-powered assistant.

> **Important:** The source notebook and Streamlit app are included. The dataset is not included. You must provide a dataset you are legally allowed to use. This project uses static dataset records; it does not provide live restaurant availability, bookings, or customer-level collaborative filtering.

## Project highlights

- **Data preparation:** cleans ratings, cost-for-two, votes, categories, missing values, and duplicate rows.
- **EDA:** explores rating distributions, city/area counts, rating vs. votes, cost vs. rating, ordering and booking options, restaurant types, and cuisines.
- **Review NLP:** creates review text and applies NLTK VADER compound sentiment scoring.
- **Restaurant intelligence:** engineers popularity, value, and hidden-gem scores.
- **Rating prediction:** trains a Random Forest regression pipeline and evaluates it with MAE, RMSE, and R².
- **Explainability:** reports global Random Forest feature importance and human-readable recommendation reasons.
- **Recommendations:** filters by city, cuisine, budget, rating, online ordering, and table booking; ranks candidates using a weighted preference score.
- **Similarity search:** represents restaurant metadata with TF-IDF and ranks similar profiles with cosine similarity.
- **Interactive app:** Streamlit dashboard with Overview, AI Recommendations, Hidden Gems, and AI Restaurant Assistant tabs.

## Repository structure

```text
ai-restaurant-intelligence/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── data/
│   └── README.md
└── notebooks/
    └── AI_Powered_Restaurant_Intelligence_Recommendation.ipynb
```

The generated enriched CSV belongs in `data/` locally, but is ignored by Git by default.

## Technology stack

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- NLTK VADER
- TF-IDF and cosine similarity
- Streamlit
- Groq API (optional LLM assistant)
- Jupyter Notebook

## Dataset expectations

The notebook expects a CSV named `zomato.csv` in the project root. It checks both the current working directory and its parent directory (to support running from the `notebooks/` folder). Update `DATA_PATH` if your filename or location differs.

Expected source columns:

`url`, `address`, `name`, `online_order`, `book_table`, `rate`, `votes`, `phone`, `location`, `rest_type`, `dish_liked`, `cuisines`, `approx_cost(for two people)`, `reviews_list`, `menu_item`, `listed_in(type)`, `listed_in(city)`.

The notebook checks for these expected columns and creates derived fields such as `rating_numeric`, `cost_numeric`, `sentiment_score`, `value_score`, and `hidden_gem_score`.

## Local setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/ai-restaurant-intelligence.git
cd ai-restaurant-intelligence
```

### 2. Create and activate a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Add the source dataset

Put your authorized source CSV at:

```text
zomato.csv
```

This file is excluded from Git by the root `*.csv` ignore rule. Keep raw and enriched datasets out of the public repository unless you have explicit redistribution rights.

### 5. Run the notebook

```bash
jupyter notebook
```

Open `notebooks/AI_Powered_Restaurant_Intelligence_Recommendation.ipynb`.

If the notebook is inside `notebooks/`, either:
- change `DATA_PATH = "zomato.csv"` to `DATA_PATH = "../zomato.csv"`, or
- move the source CSV into `notebooks/` and keep the default path.

Run all cells from top to bottom. The final export cell creates:

```text
zomato_restaurant_intelligence.csv
```

Move the exported file to:

```text
data/zomato_restaurant_intelligence.csv
```

The Streamlit app expects that exact path.

### 6. Configure the optional Groq assistant

Copy the example environment file:

```bash
cp .env.example .env
```

Edit `.env` and set your own API key:

```env
GROQ_API_KEY=your_real_key
```

Never commit `.env`, paste API keys into source code, or publish a key in notebook outputs. If a key was ever committed or shared, revoke/rotate it in the provider dashboard. Environment variables are loaded by `python-dotenv`. The dashboard's non-LLM features can still be used without a key; the assistant requires the Groq package and a valid key.

### 7. Run Streamlit

```bash
streamlit run app.py
```

## How the recommendation score works

The Streamlit app uses a weighted score with these components:

| Component | Weight |
|---|---:|
| Rating | 30% |
| Review sentiment | 20% |
| Popularity (log votes, normalized) | 15% |
| Cuisine match | 15% |
| Budget score | 10% |
| Online-order preference | 5% |
| Table-booking preference | 5% |

The result is scaled to 0–100 and displayed as a **match score**, not a probability that the user will like the restaurant.

The notebook also defines a reusable `recommend_restaurants()` function. Its scoring implementation is related to, but not identical to, the Streamlit app's ranking calculation. Keep the two implementations synchronized if you change weights or business rules.

## Methodology notes and limitations

1. **Static data:** records may be old or incomplete. Ratings, prices, restaurant status, and ordering/booking options should not be treated as current.
2. **No live booking:** `book_table` is a dataset field, not a live reservation integration.
3. **No user-history personalization:** this is content/preference-based ranking, not collaborative filtering.
4. **VADER limitations:** VADER is a general-purpose lexicon sentiment tool. It may misread sarcasm, mixed-language reviews, domain-specific terms, and negation.
5. **Review text construction:** the notebook combines `reviews_list` and `dish_liked`; this can introduce non-review text into the sentiment signal.
6. **Heuristic scores:** `value_score`, `popularity_score`, and `hidden_gem_score` are project-defined analytical scores, not official Zomato metrics.
7. **Rating model:** the Random Forest predicts listed ratings from available listing attributes. This is a predictive experiment, not proof of causal factors. Random train/test splitting may overestimate performance when duplicate or near-duplicate restaurants exist.
8. **Recommendation weights:** weights are hand-set and should be validated with user feedback or offline evaluation.
9. **Data licensing:** confirm the dataset's terms before sharing raw or derived records publicly.

## Improvements recommended

- Add automated tests for parsing, scoring, and missing-column handling.
- Move data cleaning and recommendation logic into reusable modules under `src/`.
- Add data validation and explicit handling for missing/constant values.
- Use group-aware or time-aware validation where appropriate; investigate duplicate/near-duplicate leakage.
- Compare VADER against a domain-appropriate transformer model.
- Add ranking evaluation (Precision@K, Recall@K, NDCG@K) using relevance labels or user feedback.
- Add caching for expensive preprocessing and similarity calculations.
- Add structured logging, exception handling, and API timeout/retry handling.
- Store the model and preprocessing pipeline only if inference is intended to use the trained rating model; the current dashboard's ranking is a separate weighted heuristic.

## GitHub upload

See the section below for commands. Create an empty GitHub repository first, then push this folder.

```bash
git init
git add .
git status
git commit -m "Initial commit: restaurant intelligence recommendation system"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/ai-restaurant-intelligence.git
git push -u origin main
```

Before `git add .`, verify `.env`, raw CSV files, enriched CSV files, and private data are not included.

## Suggested GitHub repository description

`AI-powered restaurant intelligence using Python, NLP, machine learning, explainable recommendations, hidden-gem discovery, and Streamlit.`

## Suggested topics

`python` `machine-learning` `natural-language-processing` `recommendation-system` `streamlit` `scikit-learn` `pandas` `nltk` `tfidf` `explainable-ai` `zomato`

## Author

Add your name, LinkedIn, and contact details here if you want them displayed publicly.
