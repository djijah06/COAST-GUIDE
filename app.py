import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion, Pipeline

st.set_page_config(page_title="Coast Guide", page_icon="🌴")

AREAS = ["nyali", "bamburi", "diani", "old town"]
EXAMPLES = [
    "Which beach is best for toddlers in Nyali?",
    "Where can our group of 10 eat Swahili food?",
    "I'm travelling alone, where can I see animals?",
    "What is there to do in Old Town?",
]


def build_model():
    """Words + character patterns, then logistic regression."""
    features = FeatureUnion([
        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2))),
        ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 4))),
    ])
    return Pipeline([("features", features), ("clf", LogisticRegression(C=10, max_iter=1000))])


@st.cache_resource
def load_everything():
    questions = pd.read_csv("questions.csv").dropna(subset=["question"])
    places = pd.read_csv("places.csv").dropna(subset=["name"]).reset_index(drop=True)
    places["good_for_list"] = places["good_for"].fillna("").apply(
        lambda s: [x.strip() for x in s.split(";") if x.strip()]
    )

    intent_model = build_model().fit(questions["question"], questions["intent"])
    audience_model = build_model().fit(questions["question"], questions["audience"])

    desc_vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
    desc_matrix = desc_vectorizer.fit_transform(places["description"].fillna(""))
    return intent_model, audience_model, places, desc_vectorizer, desc_matrix


intent_model, audience_model, places, desc_vectorizer, desc_matrix = load_everything()


def recommend(question, top_n=5):
    intent = intent_model.predict([question])[0]
    audience = audience_model.predict([question])[0]

    candidates = places[places["type"] == intent]
    q = question.lower()
    mentioned = [a for a in AREAS if a in q]

    sims = cosine_similarity(desc_vectorizer.transform([question]), desc_matrix)[0]
    scored = []
    for idx, row in candidates.iterrows():
        score = sims[idx]
        if mentioned and str(row["area"]).lower() in mentioned:
            score += 2.0
        if audience != "unspecified" and audience in row["good_for_list"]:
            score += 1.0
        scored.append((score, row))
    scored.sort(key=lambda x: x[0], reverse=True)

    top = [row for _, row in scored[:top_n]]
    in_area = sum(1 for r in top if str(r["area"]).lower() in mentioned) if mentioned else 0
    return intent, audience, mentioned, in_area, top


# ---------- Page ----------
st.title("🌴 Coast Guide")
st.write(
    "Ask a question about places to visit in **Nyali, Bamburi, Diani or Old Town** "
    "and get suggestions for beaches, history, wildlife, food and activities."
)

if "q" not in st.session_state:
    st.session_state.q = ""


def use_example(text):
    st.session_state.q = text


st.write("Try an example:")
for i, ex in enumerate(EXAMPLES):
    st.button(ex, key=f"ex{i}", on_click=use_example, args=(ex,))

question = st.text_input("Your question", key="q", placeholder="e.g. Which beach is best for kids in Diani?")

if question.strip():
    intent, audience, mentioned, in_area, top = recommend(question.strip())

    st.caption(f"Understood as: **{intent}** | who: **{audience}**")

    if mentioned and in_area < len(top):
        area_text = ", ".join(a.title() for a in mentioned)
        st.info(
            f"I only have {in_area} {intent} place(s) in {area_text}. "
            "The rest of the list shows places from other areas."
        )

    for row in top:
        st.subheader(row["name"])
        st.write(row["description"])
        st.caption(
            f"{row['area']} | {row['type']} | good for: {row['good_for']} | cost: {row['cost_level']}"
        )

with st.expander("About this app"):
    st.write(
        "Two small text classifiers (TF-IDF with logistic regression) predict what the visitor "
        "wants and who is asking. The app then ranks places from a small database. "
        "No language model is used, so it only suggests places in its database."
    )
    st.write(
        "On a held-out test set of 40 questions: intent accuracy about 72%, audience accuracy 80%."
    )
    st.write(
        "**Limitations:** the place records and questions are synthetic samples; costs and details are "
        "approximate and may be out of date. Swahili and Swahili-English questions are the least reliable."
    )
