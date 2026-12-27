
import os
import re
import pandas as pd
import numpy as np
import streamlit as st
from dotenv import load_dotenv
load_dotenv()

# Groq is optional: the dashboard remains usable without the LLM feature.
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

st.set_page_config(
    page_title="AI Restaurant Intelligence",
    page_icon="🍽️",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "data", "zomato_restaurant_intelligence.csv")

@st.cache_data
def load_data():
    if not os.path.exists(DATA_FILE):
        return pd.DataFrame()
    df = pd.read_csv(DATA_FILE)
    return df

df = load_data()

REQUIRED_COLUMNS = {
    "name", "listed_in(city)", "cuisines", "cost_numeric",
    "rating_numeric", "online_order", "book_table", "votes",
    "sentiment_score", "hidden_gem_score"
}
missing_columns = REQUIRED_COLUMNS.difference(df.columns)
if not df.empty and missing_columns:
    st.error("The enriched dataset is missing required columns: " + ", ".join(sorted(missing_columns)))
    st.stop()

st.title("🍽️ AI-Powered Restaurant Intelligence")
st.caption("Machine Learning + NLP + Explainable Recommendation + LLM")

if df.empty:
    st.error(
        f"'{DATA_FILE}' was not found. Run the Jupyter notebook first and "
        "execute the export cell that creates the enriched dataset."
    )
    st.stop()

# ---------------- SIDEBAR ----------------
st.sidebar.header("🔎 Your Preferences")

cities = sorted(df["listed_in(city)"].dropna().astype(str).unique())
city = st.sidebar.selectbox("City / Area", ["All"] + cities)

cuisine_values = (
    df["cuisines"]
    .dropna()
    .astype(str)
    .str.split(",")
    .explode()
    .str.strip()
)
cuisine_values = sorted([x for x in cuisine_values.unique() if x])

cuisine = st.sidebar.selectbox("Cuisine", ["All"] + cuisine_values)

max_cost = st.sidebar.number_input(
    "Maximum cost for two (₹)",
    min_value=0,
    value=1500,
    step=100
)

min_rating = st.sidebar.slider(
    "Minimum rating",
    min_value=0.0,
    max_value=5.0,
    value=4.0,
    step=0.1
)

online = st.sidebar.selectbox(
    "Online order",
    ["Any", "Yes", "No"]
)

booking = st.sidebar.selectbox(
    "Table booking",
    ["Any", "Yes", "No"]
)

top_n = st.sidebar.slider("Number of recommendations", 5, 20, 10)

# ---------------- FILTERING ----------------
filtered = df.copy()

if city != "All":
    filtered = filtered[
        filtered["listed_in(city)"].astype(str).str.contains(
            re.escape(city), case=False, na=False
        )
    ]

if cuisine != "All":
    filtered = filtered[
        filtered["cuisines"].astype(str).str.contains(
            re.escape(cuisine), case=False, na=False
        )
    ]

filtered = filtered[
    filtered["cost_numeric"].fillna(np.inf) <= max_cost
]

filtered = filtered[
    filtered["rating_numeric"].fillna(0) >= min_rating
]

if online != "Any":
    filtered = filtered[
        filtered["online_order"].astype(str).str.lower() == online.lower()
    ]

if booking != "Any":
    filtered = filtered[
        filtered["book_table"].astype(str).str.lower() == booking.lower()
    ]
# ============================================================
# CALCULATE DYNAMIC RECOMMENDATION SCORE
# ============================================================

if not filtered.empty:

    # Normalize rating
    rating_score = (
        filtered["rating_numeric"].fillna(0) / 5
    )

    # Normalize sentiment from [-1, 1] to [0, 1]
    sentiment_score = (
        filtered["sentiment_score"].fillna(0) + 1
    ) / 2

    # Log-normalized votes
    log_votes = np.log1p(
        filtered["votes"].fillna(0)
    )

    if log_votes.max() > log_votes.min():
        popularity_score = (
            (log_votes - log_votes.min()) /
            (log_votes.max() - log_votes.min())
        )
    else:
        popularity_score = pd.Series(
            0.5,
            index=filtered.index
        )

    # Cuisine preference
    if cuisine != "All":
        cuisine_score = (
            filtered["cuisines"]
            .astype(str)
            .str.lower()
            .str.contains(
                re.escape(cuisine.lower()),
                na=False
            )
            .astype(float)
        )
    else:
        cuisine_score = pd.Series(
            0.5,
            index=filtered.index
        )

    # Budget score
    if max_cost > 0:
        budget_score = (
            1 -
            (
                filtered["cost_numeric"].fillna(max_cost)
                / max_cost
            )
        ).clip(0, 1)
    else:
        budget_score = pd.Series(
            0.5,
            index=filtered.index
        )

    # Online-order preference
    if online != "Any":
        online_score = (
            filtered["online_order"]
            .astype(str)
            .str.lower()
            .eq(online.lower())
            .astype(float)
        )
    else:
        online_score = pd.Series(
            0.5,
            index=filtered.index
        )

    # Table-booking preference
    if booking != "Any":
        booking_score = (
            filtered["book_table"]
            .astype(str)
            .str.lower()
            .eq(booking.lower())
            .astype(float)
        )
    else:
        booking_score = pd.Series(
            0.5,
            index=filtered.index
        )

    # --------------------------------------------------------
    # FINAL RECOMMENDATION SCORE
    # --------------------------------------------------------

    filtered["recommendation_score"] = (
        0.30 * rating_score +
        0.20 * sentiment_score +
        0.15 * popularity_score +
        0.15 * cuisine_score +
        0.10 * budget_score +
        0.05 * online_score +
        0.05 * booking_score
    ) * 100

    filtered["recommendation_score"] = (
        filtered["recommendation_score"]
        .clip(0, 100)
        .round(2)
    )

    # --------------------------------------------------------
    # EXPLANATION
    # --------------------------------------------------------

    def generate_reason(row):

        reasons = []

        if row["rating_numeric"] >= 4.0:
            reasons.append("high rating")

        if row["sentiment_score"] > 0.25:
            reasons.append("positive customer sentiment")

        if cuisine != "All":
            if cuisine.lower() in str(row["cuisines"]).lower():
                reasons.append("cuisine match")

        if max_cost > 0:
            if row["cost_numeric"] <= max_cost:
                reasons.append("within budget")

        if online != "Any":
            if str(row["online_order"]).lower() == online.lower():
                reasons.append("online-order match")

        if booking != "Any":
            if str(row["book_table"]).lower() == booking.lower():
                reasons.append("table-booking match")

        if row["votes"] > filtered["votes"].median():
            reasons.append("strong customer engagement")

        if not reasons:
            reasons.append("overall preference match")

        return ", ".join(reasons[:5])

    filtered["why_recommended"] = filtered.apply(
        generate_reason,
        axis=1
    )
# ---------------- TABS ----------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview",
    "🤖 AI Recommendations",
    "💎 Hidden Gems",
    "💬 AI Restaurant Assistant"
])

# ---------------- OVERVIEW ----------------
with tab1:
    st.subheader("Restaurant Intelligence Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Restaurants", f"{len(filtered):,}")
    c2.metric(
        "Average Rating",
        f"{filtered['rating_numeric'].mean():.2f}" if len(filtered) else "N/A"
    )
    c3.metric(
        "Average Cost",
        f"₹{filtered['cost_numeric'].mean():,.0f}" if len(filtered) else "N/A"
    )
    c4.metric(
        "Avg. Sentiment",
        f"{filtered['sentiment_score'].mean():.2f}" if len(filtered) else "N/A"
    )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Rating Distribution")
        if len(filtered):
            rating_counts = (
                filtered["rating_numeric"]
                .round(1)
                .value_counts()
                .sort_index()
            )
            st.bar_chart(rating_counts)

    with right:
        st.subheader("Top Restaurant Types")
        if len(filtered):
            types = filtered["rest_type"].value_counts().head(10)
            st.bar_chart(types)

    st.subheader("Top Cuisines")
    if len(filtered):
        cuisines = (
            filtered["cuisines"]
            .dropna()
            .astype(str)
            .str.split(",")
            .explode()
            .str.strip()
            .value_counts()
            .head(15)
        )
        st.bar_chart(cuisines)

# ---------------- RECOMMENDATIONS ----------------
with tab2:
    st.subheader("🎯 Explainable Restaurant Recommendations")

    if filtered.empty:
        st.warning("No restaurants match the selected preferences.")
    else:
        results = filtered.sort_values(
            ["recommendation_score", "rating_numeric"],
            ascending=False
        ).head(top_n)

        for i, (_, row) in enumerate(results.iterrows(), start=1):
            with st.container(border=True):
                col1, col2, col3 = st.columns([4, 1, 1])

                with col1:
                    st.markdown(f"### {i}. {row['name']}")
                    st.write(
                        f"**Cuisine:** {row['cuisines']}  \n"
                        f"**Type:** {row['rest_type']}  \n"
                        f"**Area:** {row['listed_in(city)']}"
                    )

                with col2:
                    st.metric(
                        "Match",
                        f"{row['recommendation_score']:.1f}%"
                    )

                with col3:
                    st.metric(
                        "Rating",
                        f"{row['rating_numeric']:.1f}/5"
                    )

                st.write(
                    f"💰 **₹{row['cost_numeric']:,.0f} for two**  |  "
                    f"👍 **{int(row['votes']):,} votes**  |  "
                    f"🧠 **Sentiment: {row['sentiment_score']:.2f}**"
                )

                st.info(
                    "Why recommended: "
                    + str(row.get("why_recommended", "Preference match"))
                )

# ---------------- HIDDEN GEMS ----------------
with tab3:
    st.subheader("💎 Hidden Gem Discovery")

    gems = filtered.sort_values(
        ["hidden_gem_score", "rating_numeric"],
        ascending=False
    ).head(20)

    if gems.empty:
        st.warning("No hidden gems found for the selected filters.")
    else:
        st.dataframe(
            gems[[
                "name",
                "rating_numeric",
                "votes",
                "cost_numeric",
                "cuisines",
                "listed_in(city)",
                "hidden_gem_score"
            ]].rename(columns={
                "name": "Restaurant",
                "rating_numeric": "Rating",
                "votes": "Votes",
                "cost_numeric": "Cost for Two",
                "cuisines": "Cuisine",
                "listed_in(city)": "City",
                "hidden_gem_score": "Hidden Gem Score"
            }),
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Hidden Gem Score is an analytical score based on rating, review "
        "sentiment and relatively lower popularity. It is not an official Zomato metric."
    )

# ---------------- LLM ASSISTANT ----------------
with tab4:
    st.subheader("💬 AI Restaurant Assistant")

    st.write(
        "Ask the assistant for restaurant suggestions. The LLM receives "
        "only the filtered restaurants and their model-generated signals."
    )

    question = st.text_area(
        "Ask something like:",
        placeholder=(
            "I want a budget-friendly North Indian restaurant with good "
            "reviews and online ordering. Explain your recommendations."
        )
    )

    api_key = os.getenv("GROQ_API_KEY", "")

    if not api_key:
        st.warning(
            "Groq API key not found. Add GROQ_API_KEY to your .env file."
        )

    if st.button("✨ Ask AI", type="primary"):
        if not question.strip():
            st.warning("Enter a question first.")
        elif not GROQ_AVAILABLE:
            st.error("Install Groq first: pip install groq")
        elif not api_key:
            st.error("Add your Groq API key or set GROQ_API_KEY.")
        elif filtered.empty:
            st.warning("There are no matching restaurants to analyze.")
        else:
            context_df = filtered.sort_values(
                ["recommendation_score", "rating_numeric"],
                ascending=False
            ).head(10)

            context = context_df[[
                "name",
                "rating_numeric",
                "votes",
                "cost_numeric",
                "cuisines",
                "rest_type",
                "listed_in(city)",
                "sentiment_score",
                "recommendation_score",
                "why_recommended"
            ]].to_dict("records")

            prompt = f"""
You are a restaurant recommendation assistant.

Use ONLY the restaurant records supplied below.
Do not invent restaurant names, prices, ratings, cuisines, availability,
reviews or facts that are not present in the data.

Explain recommendations clearly and briefly.
Distinguish between:
- observed dataset facts
- model-generated recommendation scores

User request:
{question}

Restaurant records:
{context}
"""

            try:
                client = Groq(api_key=api_key)

                response = client.chat.completions.create(
                    model="openai/gpt-oss-120b",
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a helpful restaurant intelligence "
                                "assistant. Ground every answer in the supplied data."
                            )
                        },
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.3,

                )

                st.markdown("### 🤖 AI Answer")
                st.write(response.choices[0].message.content)

            except Exception as e:
                st.error(f"LLM request failed: {e}")

st.divider()
st.caption(
    "Built with Python, Pandas, Scikit-learn, NLP and Streamlit. "
    "LLM explanations are grounded in the recommendation results."
)
