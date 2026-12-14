from pathlib import Path
from io import BytesIO
from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report


# ---------------------------------------------------------------
# Page settings
# ---------------------------------------------------------------
st.set_page_config(
    page_title="HumanError AI",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="collapsed"
)

RED = "#D91E2E"
RED_LIGHT = "#FF4D5A"


def html(markup):
    """Render HTML without Markdown treating it as a code block."""
    cleaned = "\n".join(line.strip() for line in markup.strip().splitlines())
    st.markdown(cleaned, unsafe_allow_html=True)


# ---------------------------------------------------------------
# Styling
# ---------------------------------------------------------------
html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Montserrat:wght@600;700;800&display=swap');

html, body, [class*="css"], .stApp, .stMarkdown, p, li, label, textarea {
    font-family: 'DM Sans', sans-serif !important;
}
.stApp { background: #0B0B0C; color: #F5F5F3; }
[data-testid="stHeader"] { background: transparent; }
footer, #MainMenu { visibility: hidden; }
.block-container { max-width: 1120px; padding-top: 2.2rem; padding-bottom: 4rem; }

h1, h2, h3, h4 {
    font-family: 'Montserrat', sans-serif !important;
    font-weight: 800 !important;
    letter-spacing: -0.02em;
}

/* Hero */
.hero { padding: 2.2rem 0 1.6rem 0; border-bottom: 1px solid #26262A; margin-bottom: 1.2rem; }
.brand {
    font-family: 'Montserrat', sans-serif; font-weight: 800;
    font-size: clamp(2.8rem, 7vw, 5.2rem); line-height: 1; letter-spacing: -0.03em; color: #F5F5F3;
}
.brand .ai { color: #FF4D5A; }
.hero-bar { width: 96px; height: 8px; background: #D91E2E; margin: 1.1rem 0 1.1rem 0; border-radius: 2px; }
.hero-title { font-family: 'Montserrat', sans-serif; font-weight: 700; font-size: 1.5rem; margin: 0; }
.hero-text { color: #B5B5BA; font-size: 1.1rem; max-width: 640px; margin: .6rem 0 0 0; line-height: 1.55; }
.hero-note { color: #8A8A90; font-size: .9rem; margin-top: 1rem; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #26262A; }
.stTabs [data-baseweb="tab"] {
    height: 52px; padding: 0 20px; border-radius: 10px 10px 0 0;
    font-family: 'Montserrat', sans-serif; font-weight: 700; color: #B5B5BA;
}
.stTabs [aria-selected="true"] { color: #FFFFFF !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #D91E2E !important; height: 4px; }

/* Inputs */
textarea {
    background: #141416 !important; color: #F5F5F3 !important;
    border: 1px solid #2E2E33 !important; border-radius: 14px !important; font-size: 1.05rem !important;
}
textarea:focus { border-color: #D91E2E !important; box-shadow: 0 0 0 2px rgba(217,30,46,.35) !important; }
[data-testid="stWidgetLabel"] p { font-weight: 700; }

/* Buttons */
.stButton > button {
    width: 100%; min-height: 48px; border-radius: 12px; font-weight: 700;
    border: 1px solid #2E2E33; background: #141416; color: #F5F5F3; transition: all .15s ease;
}
.stButton > button:hover { border-color: #D91E2E; color: #FFFFFF; background: #1B1B1E; }
.stButton > button[kind="primary"] { background: #D91E2E; border: 1px solid #D91E2E; color: #FFFFFF; }
.stButton > button[kind="primary"]:hover { background: #F0283A; border-color: #F0283A; }
.stButton > button:focus-visible { outline: 3px solid #FF4D5A; outline-offset: 2px; }

/* Result card */
.result {
    background: #141416; border: 1px solid #2E2E33; border-left: 10px solid #D91E2E;
    border-radius: 16px; padding: 1.8rem 2rem; margin-top: 1.2rem;
}
.result .kicker { color: #8A8A90; font-weight: 700; font-size: .95rem; margin: 0; }
.result .topic {
    font-family: 'Montserrat', sans-serif; font-weight: 800; font-size: clamp(2rem, 4vw, 3rem);
    letter-spacing: -0.02em; margin: .2rem 0 .4rem 0; color: #FFFFFF;
}
.badge { display: inline-block; padding: .3rem .9rem; border-radius: 999px; font-weight: 700; font-size: .9rem; }
.badge.high { background: #D91E2E; color: #fff; }
.badge.mid { background: transparent; color: #FF4D5A; border: 2px solid #FF4D5A; }
.badge.low { background: transparent; color: #B5B5BA; border: 2px solid #55555A; }
.tip {
    background: #0B0B0C; border-radius: 12px; padding: 1rem 1.2rem; margin-top: 1.2rem;
    color: #D8D8DC; line-height: 1.55;
}
.tip b { color: #FFFFFF; }

/* Probability bars */
.pr { display: flex; align-items: center; gap: 14px; margin: 10px 0; font-size: .98rem; }
.pr .n { width: 170px; font-weight: 500; color: #D8D8DC; }
.pr .n.top { color: #FFFFFF; font-weight: 700; }
.pr .tr { flex: 1; height: 14px; background: #26262A; border-radius: 8px; overflow: hidden; }
.pr .fl { height: 14px; background: #55555A; border-radius: 8px; }
.pr .fl.top { background: #D91E2E; }
.pr .v { width: 56px; text-align: right; font-weight: 700; }
.chip { display: inline-block; background: #26262A; color: #F5F5F3; padding: .3rem .8rem; border-radius: 999px; margin: 4px 6px 0 0; font-size: .92rem; }
.sec { font-family: 'Montserrat', sans-serif; font-weight: 800; font-size: 1.15rem; margin: 1.6rem 0 .3rem 0; }

/* Stat + step cards */
.stat { background: #141416; border: 1px solid #2E2E33; border-top: 6px solid #D91E2E; border-radius: 14px; padding: 1.3rem 1.4rem; }
.stat .big { font-family: 'Montserrat', sans-serif; font-weight: 800; font-size: 2.6rem; line-height: 1; color: #FFFFFF; }
.stat .lab { color: #B5B5BA; margin-top: .5rem; font-weight: 500; }
.step { background: #141416; border: 1px solid #2E2E33; border-radius: 14px; padding: 1.4rem; height: 100%; }
.step .num {
    width: 42px; height: 42px; border-radius: 50%; background: #D91E2E; color: #fff;
    display: flex; align-items: center; justify-content: center;
    font-family: 'Montserrat', sans-serif; font-weight: 800; margin-bottom: .9rem;
}
.step h4 { margin: 0 0 .4rem 0; font-size: 1.1rem; }
.step p { color: #B5B5BA; margin: 0; line-height: 1.5; }
.note { background: #141416; border-left: 6px solid #FF4D5A; border-radius: 10px; padding: 1rem 1.3rem; color: #D8D8DC; line-height: 1.55; }
.small { color: #8A8A90; font-size: .88rem; }
[data-testid="stExpander"] { border: 1px solid #2E2E33; border-radius: 12px; background: #141416; }
</style>
""")


# ---------------------------------------------------------------
# Data settings
# ---------------------------------------------------------------
# Looks for data.csv first, then tickets.csv, in the same folder as this file
APP_FOLDER = Path(__file__).resolve().parent
DATA_FILE = next(
    (APP_FOLDER / name for name in ["data.csv", "tickets.csv"]
     if (APP_FOLDER / name).exists()),
    APP_FOLDER / "data.csv"
)

REQUIRED_COLUMNS = ["record_id", "employee_question", "policy_topic"]

EXPECTED_TOPICS = [
    "Account Access",
    "Data Handling",
    "Device Security",
    "Physical Security",
    "Incident Reporting"
]

TOPIC_TIPS = {
    "Account Access": "Use a unique password and your company's approved sign-in method. Never share logins. Ask IT to grant or remove access.",
    "Data Handling": "Share customer and business data only through approved tools, and only with people who need it. Avoid personal email and personal storage.",
    "Device Security": "Use approved devices and software, keep updates current, and do not plug in unknown USB drives or trust public Wi-Fi.",
    "Physical Security": "Keep restricted areas closed, escort visitors, and never leave devices or confidential papers unattended.",
    "Incident Reporting": "If something looks suspicious or went wrong, report it quickly to your IT or security contact before you click, reply or delete.",
}

EXAMPLES = {
    "Customer records": "A worker wants to upload customer records to personal storage.",
    "Unfamiliar visitor": "Someone finds an unfamiliar visitor inside a restricted office area.",
    "Personal USB drive": "An employee wants to use a personal USB drive at work.",
    "Suspicious email": "A worker receives a suspicious email asking for their password.",
}


# ---------------------------------------------------------------
# Validate the dataset (same checks as before)
# ---------------------------------------------------------------
def validate_dataset(data):
    missing_columns = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing_columns:
        raise ValueError("Missing required columns: " + ", ".join(missing_columns))

    if data.empty:
        raise ValueError("The CSV file has no records.")

    if data[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("The dataset contains missing values.")

    for column in ["employee_question", "policy_topic"]:
        if not data[column].map(lambda v: isinstance(v, str)).all():
            raise ValueError(column + " must contain text values.")
        data[column] = data[column].str.strip()
        if (data[column] == "").any():
            raise ValueError(column + " contains blank values.")

    ids = pd.to_numeric(data["record_id"], errors="coerce")
    if ids.isna().any():
        raise ValueError("Record IDs must be numbers.")
    if (ids % 1 != 0).any():
        raise ValueError("Record IDs must be whole numbers.")
    if ids.duplicated().any():
        raise ValueError("Record IDs must be unique.")

    if data["employee_question"].str.lower().duplicated().any():
        raise ValueError("The dataset contains duplicate questions.")

    if set(data["policy_topic"].unique()) != set(EXPECTED_TOPICS):
        raise ValueError("The dataset must contain the five expected policy topics.")

    if (data["policy_topic"].value_counts() < 2).any():
        raise ValueError("Each policy topic needs at least two records.")

    if len(data) < 10:
        raise ValueError("The dataset needs at least 10 records.")

    return data


# ---------------------------------------------------------------
# Hero
# ---------------------------------------------------------------
def show_hero(total_rows=None):
    note = (
        f"Trained on {total_rows} synthetic examples. "
        "It does not replace your company's security policies."
        if total_rows else
        "It does not replace your company's security policies."
    )
    html(f"""
    <div class="hero">
    <div class="brand">HumanError<span class="ai">AI</span></div>
    <div class="hero-bar"></div>
    <p class="hero-title">Cybersecurity Policy Assistant</p>
    <p class="hero-text">Describe a workplace situation and AI predicts which company security policy topic it relates to.</p>
    <p class="hero-note">{note}</p>
    </div>
    """)


# ---------------------------------------------------------------
# Read and check the CSV
# ---------------------------------------------------------------
if not DATA_FILE.exists():
    show_hero()
    st.error("Could not find data.csv (or tickets.csv). Put your CSV file in the same folder as app.py.")
    st.stop()

try:
    csv_contents = DATA_FILE.read_bytes()
    data = validate_dataset(pd.read_csv(BytesIO(csv_contents)))
except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
    show_hero()
    st.error("Dataset problem: " + str(error))
    st.stop()
except OSError:
    show_hero()
    st.error("The CSV file could not be opened.")
    st.stop()


# ---------------------------------------------------------------
# Train and cache the AI model (same model as before)
# ---------------------------------------------------------------
@st.cache_resource(show_spinner="Training HumanError AI...")
def train_model(csv_contents):
    dataset = validate_dataset(pd.read_csv(BytesIO(csv_contents)))

    X = dataset["employee_question"]
    y = dataset["policy_topic"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = Pipeline([
        ("text", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    report = classification_report(
        y_test, predictions, labels=EXPECTED_TOPICS,
        output_dict=True, zero_division=0
    )
    per_topic = pd.DataFrame({
        "Policy topic": EXPECTED_TOPICS,
        "Precision": [f"{report[t]['precision']:.0%}" for t in EXPECTED_TOPICS],
        "Recall": [f"{report[t]['recall']:.0%}" for t in EXPECTED_TOPICS],
        "F1 score": [f"{report[t]['f1-score']:.0%}" for t in EXPECTED_TOPICS],
        "Test examples": [int(report[t]["support"]) for t in EXPECTED_TOPICS],
    })

    results = {
        "accuracy": accuracy_score(y_test, predictions),
        "macro_f1": f1_score(y_test, predictions, average="macro", zero_division=0),
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "total_rows": len(dataset),
        "per_topic": per_topic,
        "topic_counts": dataset["policy_topic"].value_counts().reindex(EXPECTED_TOPICS),
    }
    return model, results


try:
    model, results = train_model(csv_contents)
except ValueError as error:
    show_hero()
    st.error("Training problem: " + str(error))
    st.stop()
except Exception:
    show_hero()
    st.error("The model could not be trained. Check your dataset and installed libraries.")
    st.stop()


# ---------------------------------------------------------------
# Helpers for predictions
# ---------------------------------------------------------------
def explain_words(text, topic):
    """Words in the text that pushed the model toward the predicted topic."""
    vectorizer = model.named_steps["text"]
    classifier = model.named_steps["classifier"]
    vector = vectorizer.transform([text])
    if vector.nnz == 0:
        return []
    class_index = list(classifier.classes_).index(topic)
    scores = vector.toarray()[0] * classifier.coef_[class_index]
    names = vectorizer.get_feature_names_out()
    order = np.argsort(scores)[::-1][:5]
    return [names[i] for i in order if scores[i] > 0]


def confidence_level(p):
    # With five topics, 20% is a pure guess, so these cut-offs are relative.
    if p >= 0.40:
        return "high", "Strong match"
    if p >= 0.30:
        return "mid", "Moderate match"
    return "low", "Weak match"


def set_example(text):
    st.session_state["employee_input"] = text


def clear_input():
    st.session_state["employee_input"] = ""


if "history" not in st.session_state:
    st.session_state["history"] = []


# ---------------------------------------------------------------
# Page
# ---------------------------------------------------------------
show_hero(results["total_rows"])

tab_check, tab_results, tab_how = st.tabs(
    ["Check a situation", "Model results", "How it works"]
)


# ---------------- Tab 1: check a situation ----------------
with tab_check:
    st.write("Try an example, or describe your own situation.")

    example_columns = st.columns(len(EXAMPLES))
    for column, (label, text) in zip(example_columns, EXAMPLES.items()):
        with column:
            st.button(label, key="ex_" + label, on_click=set_example, args=(text,))

    employee_input = st.text_area(
        "Enter an employee question",
        key="employee_input",
        placeholder="Example: An employee wants to use a personal USB drive at work.",
        max_chars=2000,
        height=130
    )

    predict_column, clear_column, _ = st.columns([2, 1, 3])
    with predict_column:
        predict_clicked = st.button("Predict policy topic", type="primary")
    with clear_column:
        st.button("Clear", on_click=clear_input)

    if predict_clicked:
        text = employee_input.strip()

        if not text:
            st.warning("Enter a workplace situation first.")
        elif len(text) < 5:
            st.warning("Add a little more detail so the model has something to work with.")
        else:
            try:
                probabilities = model.predict_proba([text])[0]
                classes = list(model.classes_)
                order = np.argsort(probabilities)[::-1]
                topic = classes[order[0]]
                top_p = float(probabilities[order[0]])
                level, level_label = confidence_level(top_p)
                words = explain_words(text, topic)

                bars = ""
                for rank, i in enumerate(order):
                    top = " top" if rank == 0 else ""
                    bars += (
                        f'<div class="pr"><span class="n{top}">{escape(classes[i])}</span>'
                        f'<div class="tr"><div class="fl{top}" style="width:{probabilities[i]*100:.1f}%"></div></div>'
                        f'<span class="v">{probabilities[i]:.0%}</span></div>'
                    )

                if words:
                    chips = "".join(f'<span class="chip">{escape(w)}</span>' for w in words)
                    words_html = f'<div class="sec">Words that pointed to this topic</div>{chips}'
                else:
                    words_html = (
                        '<div class="sec">Words that pointed to this topic</div>'
                        '<span class="small">None of these words appear in the training examples, '
                        'so treat this prediction as a guess.</span>'
                    )

                html(f"""
                <div class="result">
                <p class="kicker">Predicted policy topic</p>
                <div class="topic">{escape(topic)}</div>
                <span class="badge {level}">{level_label} ({top_p:.0%})</span>
                <div class="sec">How the model scored every topic</div>
                {bars}
                {words_html}
                <div class="tip"><b>General reminder:</b> {escape(TOPIC_TIPS[topic])}<br>
                <span class="small">This is general best practice, not your company's policy.</span></div>
                </div>
                """)

                st.caption(
                    "This is an AI prediction, not a final security decision. "
                    "Scores are relative because the model learned from a small dataset. "
                    "Check the actual company policy before taking action."
                )

                st.session_state["history"].insert(
                    0, {"Situation": text, "Predicted topic": topic, "Confidence": f"{top_p:.0%}"}
                )
                st.session_state["history"] = st.session_state["history"][:5]

            except Exception:
                st.error("The prediction could not be completed. Try describing the situation another way.")

    if st.session_state["history"]:
        with st.expander("Recent checks (kept only while this page is open)"):
            st.dataframe(pd.DataFrame(st.session_state["history"]), hide_index=True)


# ---------------- Tab 2: model results ----------------
with tab_results:
    st.markdown("### How well does it work?")
    st.caption("Actual held-out results from the loaded synthetic dataset.")

    s1, s2, s3, s4 = st.columns(4)
    for column, value, label in [
        (s1, f"{results['accuracy']:.1%}", "Test accuracy"),
        (s2, f"{results['macro_f1']:.1%}", "Macro F1 score"),
        (s3, str(results["training_rows"]), "Training records"),
        (s4, str(results["testing_rows"]), "Testing records"),
    ]:
        with column:
            html(f'<div class="stat"><div class="big">{value}</div><div class="lab">{label}</div></div>')

    st.caption(
        "These scores measure performance on the held-out test examples, "
        "not guaranteed real-world accuracy."
    )

    st.markdown("### Results by policy topic")
    st.dataframe(results["per_topic"], hide_index=True)

    st.markdown("### Training data by topic")
    try:
        st.bar_chart(results["topic_counts"], color=RED)
    except TypeError:
        st.bar_chart(results["topic_counts"])


# ---------------- Tab 3: how it works ----------------
with tab_how:
    st.markdown("### From words to a policy topic")

    steps = [
        ("1", "Situation", "An employee describes a workplace situation in their own words."),
        ("2", "TF-IDF", "The text is changed into numbers that show which words and word pairs matter."),
        ("3", "Logistic Regression", "The model compares those numbers with the patterns it learned from training examples."),
        ("4", "Prediction", "It picks one of five policy topics and scores how likely each one is."),
    ]
    for column, (num, title, body) in zip(st.columns(4), steps):
        with column:
            html(f'<div class="step"><div class="num">{num}</div><h4>{title}</h4><p>{body}</p></div>')

    left, right = st.columns(2)
    with left:
        st.markdown("### Limitations")
        st.write("""
- The dataset contains only 50 synthetic examples.
- Real employee questions may be different.
- The model can make incorrect predictions.
- It does not check actual company policies.
- It does not determine whether an action is safe.
- Real business use would require more data and testing.
""")
    with right:
        st.markdown("### Privacy")
        html("""
        <div class="note">This prototype does not send employee questions to external AI services
        or save them to a separate database. Recent checks stay in your browser session only.</div>
        """)

st.markdown("<br>", unsafe_allow_html=True)
st.caption("HumanError AI | Beginner Cybersecurity AI Project")
