# ============================================================
#
#  Requirements
#  ─────────────────────────────────────────────────────────────
#  pip install "streamlit>=1.37" pandas scikit-learn joblib vaderSentiment \
#              chromadb sentence-transformers groq
#
#  Folder layout expected beside this file
#  ─────────────────────────────────────────────────────────────
#  text_features.py             ← custom transformer used by the sentiment model
#  model/
#    sentiment_model.joblib     ← TF-IDF + VADER + classifier (single pipeline)
#    category_model.joblib      ← TF-IDF + classifier (single pipeline)
#  chroma_db/                   ← folder downloaded from Colab (LangChain Chroma)
#  data/
#    zends_feedback_clean.csv   ← historical feedback (or new_data.csv)
#    feedback_log.csv           ← written at runtime (auto-created)
#  api_key.env                  ← contains GROQ_API_KEY=gsk_...
# ============================================================
from __future__ import annotations

import os, re, sys
import joblib
import pandas as pd
import streamlit as st
from datetime import datetime

# ── Paths & config ─────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:                 # lets joblib find text_features.py
    sys.path.insert(0, BASE_DIR)
MODEL_DIR  = os.path.join(BASE_DIR, "model")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
DATA_DIR   = os.path.join(BASE_DIR, "data")
LOG_FILE   = os.path.join(DATA_DIR, "feedback_log.csv")      # live feedback (runtime)

# Windows Explorer hides extensions, so "api_key.env" may really be "api_key.env.txt"
ENV_CANDIDATES = [
    os.path.join(BASE_DIR, "api_key.env"),
    os.path.join(BASE_DIR, "api_key.env.txt"),
    os.path.join(BASE_DIR, ".env"),
]

COLLECTION_NAME = "langchain"                      # LangChain's default (rag_.ipynb set none)
EMBED_MODEL     = "intfloat/multilingual-e5-large" # MUST match the model used in rag_.ipynb
GROQ_MODEL      = "openai/gpt-oss-120b"            # same LLM as rag_.ipynb
LLM_CONTEXT_CHUNKS = 3                             # chunks sent to the LLM (k=3, same as rag_.ipynb)


# Same system prompt as rag_.ipynb
SYSTEM_PROMPT = (
    "You are an assistant for question-answering task. Use the following pieces of context "
    "to answer the question at the end. "
    "Use two sentences maximum and keep the answer concise. "
    "If the question is not related to the context, politely respond that you are tuned to "
    "only answer questions that are related to the context. "
    "Answer all the questions to best of your ability."
)


def _find_history_file() -> str:
    for name in ("zends_feedback_clean.csv", "new_data.csv"):
        p = os.path.join(DATA_DIR, name)
        if os.path.exists(p):
            return p
    if os.path.isdir(DATA_DIR):
        for f in sorted(os.listdir(DATA_DIR)):
            if f.lower().endswith(".csv") and f.lower() != "feedback_log.csv":
                return os.path.join(DATA_DIR, f)
    return os.path.join(DATA_DIR, "zends_feedback_clean.csv")


HIST_FILE = _find_history_file()

# ── Keyword override (same rules as original app) ──────────────────────────────
# Matching is now whole-word (\bkw\b, optional plural "s") so "sim" no longer fires
# on "simple"/"similar", "call" on "called", "vm" inside other words, etc.
_KEYWORD_RULES = [
    ("Cloud & Data Center Services", ["virtual machine", "cloud", "storage", "vm"]),
    ("IoT & Smart Solutions",        ["sensor", "iot", "traffic", "parking", "fleet", "predictive maintenance"]),
    ("Billing & Payments",           ["bill", "payment", "charge", "refund", "invoice"]),
    ("Mobile Network",               ["sim", "roaming", "5g", "call", "signal"]),
    ("Broadband Service",            ["broadband", "router", "fiber", "wifi", "internet speed"]),
]


def _has_keyword(text: str, kws: list[str]) -> bool:
    return any(re.search(rf"\b{re.escape(k)}s?\b", text) for k in kws)


def override_category_by_keywords(text: str, predicted: str) -> str:
    t = text.lower()
    for category, kws in _KEYWORD_RULES:
        if _has_keyword(t, kws):
            return category
    return predicted


# ── Model loading (cached once per session) ────────────────────────────────────
# Each model is ONE scikit-learn Pipeline (TF-IDF [+ VADER] -> classifier) that takes the
# RAW review text. No stemming, stop-word removal, CountVectorizer or MinMaxScaler needed.
@st.cache_resource
def load_models():
    import text_features  # noqa: F401  (registers VaderFeatures so joblib can un-pickle the model)
    return {
        "sent": joblib.load(os.path.join(MODEL_DIR, "sentiment_model.joblib")),
        "cat":  joblib.load(os.path.join(MODEL_DIR, "category_model.joblib")),
    }


def get_groq_key() -> str | None:
    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key.strip()
    for path in ENV_CANDIDATES:
        if not os.path.exists(path):
            continue
        pairs, bare = {}, []
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    k, v = line.split("=", 1)
                    pairs[k.replace("export ", "").strip()] = v.strip().strip("\"'")
                else:
                    bare.append(line.strip("\"'"))
        if pairs.get("GROQ_API_KEY"):
            return pairs["GROQ_API_KEY"]
        for v in pairs.values():
            if v.startswith("gsk_"):
                return v
        if bare:
            return bare[0]
    return None


@st.cache_resource
def _make_groq_client(api_key: str):
    from groq import Groq
    return Groq(api_key=api_key)


def load_groq_client():
    """Not cached when the key is missing, so adding the key later just works."""
    key = get_groq_key()
    if not key:
        return None
    try:
        return _make_groq_client(key)
    except Exception:
        return None


@st.cache_resource
def load_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


@st.cache_resource
def load_chroma():
    import chromadb
    if not os.path.exists(os.path.join(CHROMA_DIR, "chroma.sqlite3")):
        raise FileNotFoundError(f"No Chroma database found in {CHROMA_DIR}")
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    names = [c if isinstance(c, str) else c.name for c in client.list_collections()]
    if not names:
        raise RuntimeError("Chroma database has no collections.")
    name = COLLECTION_NAME if COLLECTION_NAME in names else names[0]
    return client.get_collection(name)


# ── Sentiment + Category helpers ──────────────────────────────────────────────
NEUTRAL_CONFIDENCE_THRESHOLD = 0.75

QUESTION_OPENERS = (
    "what ", "which ", "how ", "when ", "where ", "who ", "why ",
    "is there", "are there", "do you", "does the", "can i", "can you",
    "could you", "tell me", "explain", "list ", "show me",
    "i would like to know", "i want to know", "do you offer",
    "what services", "which services", "what internet", "what plans",
    "what are the", "what is the",
)


def _is_informational(text: str) -> bool:
    t = text.lower().strip()
    return t.endswith("?") or any(t.startswith(op) for op in QUESTION_OPENERS)


def _predict(text: str, model) -> tuple[str, float | None]:
    proba = model.predict_proba([text.strip()])[0]
    i = int(proba.argmax())
    return str(model.classes_[i]), float(proba[i])


def predict_sentiment(text: str, models: dict) -> tuple[str, float | None]:
    label, proba = _predict(text, models["sent"])
    return label.strip().title(), proba


def predict_category(text: str, models: dict) -> str:
    return _predict(text, models["cat"])[0]


def analyse(text: str, models: dict) -> tuple[str, float | None, str]:
    """Returns (sentiment, confidence, category). Handles mixed-sentiment messages."""
    connectors = re.split(r"\b(but|however|although|yet|though)\b", text, flags=re.IGNORECASE)
    parts = [
        p.strip() for p in connectors
        if p.strip() and p.lower() not in ("but", "however", "although", "yet", "though")
    ]

    if len(parts) >= 2:
        sentiments = [predict_sentiment(p, models)[0] for p in parts]
        unique = set(sentiments)
        if len(unique) > 1 and "Negative" in unique:
            neg_part = parts[sentiments.index("Negative")]
            cat_raw  = predict_category(neg_part, models)
            category = override_category_by_keywords(neg_part, cat_raw)
            return "Mixed", None, category

    label, conf = predict_sentiment(text, models)
    cat_raw     = predict_category(text, models)
    category    = override_category_by_keywords(text, cat_raw)

    # Neutral-intent override for plain questions mislabelled at low confidence
    if label in ("Negative", "Positive") and _is_informational(text):
        if conf is None or conf < NEUTRAL_CONFIDENCE_THRESHOLD:
            label = "Neutral"

    return label, conf, category


# ── RAG helpers ────────────────────────────────────────────────────────────────
def get_embedding(text: str) -> list[float]:
    # Same as LangChain HuggingFaceEmbeddings.embed_query used when the DB was built
    emb = load_embedder().encode(text.replace("\n", " "))
    return [float(x) for x in emb]


def retrieve(text: str, category: str = "", top_k: int = 3) -> tuple[list[dict], str | None]:
    try:
        collection = load_chroma()
    except Exception as e:
        return [], f"ChromaDB unavailable: {e}"
    try:
        n = collection.count()
        if n == 0:
            return [], "ChromaDB collection has 0 chunks."
        results = collection.query(
            query_embeddings=[get_embedding(text)],
            n_results=min(top_k, n),
        )
    except Exception as e:
        return [], str(e)

    docs      = results.get("documents", [[]])[0]
    ids       = results.get("ids", [[]])[0]
    distances = results.get("distances", [[]])[0]
    metas     = results.get("metadatas", [[]])[0]

    chunks = []
    for doc, cid, dist, meta in zip(docs, ids, distances, metas):
        meta = meta or {}
        source = os.path.basename(str(meta.get("source", "policy_doc")).replace("\\", "/"))
        chunks.append({
            "text":     doc,
            "source":   source,
            "page":     meta.get("page", "—"),
            "distance": round(float(dist), 4),
        })
    return chunks, None


def build_reply(text: str, sentiment: str, category: str, chunks: list[dict]) -> str:
    """Template-based reply (no LLM, instant)."""
    if not chunks:
        policy_note = "Our team will follow up based on our standard service policies."
    else:
        policy_note = (
            f"Based on our policy documents, here is what we found: "
            f"{chunks[0]['text'][:300].strip()}…"
        )

    greetings = {
        "Negative": "We sincerely apologise for the inconvenience you've experienced.",
        "Positive": "Thank you for your kind words — we're delighted to hear this!",
        "Neutral":  "Thank you for getting in touch with us.",
        "Mixed":    "Thank you for your honest feedback. We're glad parts of your experience were positive.",
    }
    opening = greetings.get(sentiment, "Thank you for your feedback.")
    return (
        f"{opening} Regarding your {category} query: {policy_note} "
        "If you need further assistance, our support team is available 24/7."
    )


def build_reply_llm(text: str, sentiment: str, category: str, chunks: list[dict]) -> str:
    """Every reply comes from the Groq LLM, grounded in the retrieved policy chunks
    (same flow as rag_.ipynb: system prompt + context + question -> llm.invoke)."""
    client = load_groq_client()
    if client is None:
        return build_reply(text, sentiment, category, chunks) + \
            "\n\n*(Groq API key not found in api_key.env — showing template reply.)*"

    if not chunks:
        return "Thank you for reaching out. Our support team will get back to you shortly."

    # chunks are already ordered closest-first by Chroma; keep that order
    context = "\n\n".join(c["text"].strip() for c in chunks[:LLM_CONTEXT_CHUNKS])

    try:
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            temperature=0,
            max_completion_tokens=600,          # headroom: gpt-oss spends tokens on reasoning
            extra_body={"reasoning_effort": "low"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": f"{context}\n\n{text}"},
            ],
        )
        reply = (resp.choices[0].message.content or "").strip()
        if not reply:
            return build_reply(text, sentiment, category, chunks)
        return reply
    except Exception as e:
        return build_reply(text, sentiment, category, chunks) + f"\n\n*(LLM unavailable: {e})*"


# ── Log & Data helpers ─────────────────────────────────────────────────────────
LOG_COLUMNS  = ["time", "feedback_text", "service_category", "sentiment"]
DATA_COLUMNS = ["feedback_text", "service_category", "sentiment"]


def save_log(text: str, sentiment: str, category: str):
    os.makedirs(DATA_DIR, exist_ok=True)
    row = pd.DataFrame([{
        "time":             datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "feedback_text":    text,
        "service_category": category,
        "sentiment":        sentiment,
    }])
    write_header = (not os.path.exists(LOG_FILE)) or os.path.getsize(LOG_FILE) == 0
    row.to_csv(LOG_FILE, mode="a", header=write_header, index=False)


def _safe_read_csv(path: str, columns: list) -> pd.DataFrame:
    """Always returns a DataFrame with exactly `columns` (survives missing/empty/corrupt files)."""
    empty = pd.DataFrame(columns=columns)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return empty
    try:
        df = pd.read_csv(path, on_bad_lines="skip")
    except Exception:
        return empty
    for col in columns:
        if col not in df.columns:
            df[col] = pd.NA
    return df[columns]


def load_live() -> pd.DataFrame:
    return _safe_read_csv(LOG_FILE, LOG_COLUMNS)


# ── Recommendations ──────────────────────────────────────────────────────────
ISSUE_KEYWORDS = {
    "slow speed":       ["slow", "speed", "lag", "latency"],
    "disconnection":    ["disconnect", "drop", "unstable", "interrupt"],
    "billing error":    ["bill", "charge", "overcharg", "invoice", "payment"],
    "no signal":        ["signal", "coverage", "dead zone", "no network"],
    "poor support":     ["support", "agent", "rude", "unhelpful", "wait"],
    "activation issue": ["activat", "sim", "setup", "configure"],
    "outage":           ["outage", "down", "unavailabl"],
}


def detect_issues(texts: list[str]) -> list[str]:
    combined = " ".join(str(t) for t in texts).lower()
    return [label for label, kws in ISSUE_KEYWORDS.items() if any(kw in combined for kw in kws)]


def build_recommendations(df: pd.DataFrame, retrieve_fn=None) -> list[dict]:
    recs = []
    negative_df = df[df["sentiment"].isin(["Negative", "Mixed"])]
    for cat, group in negative_df.groupby("service_category"):
        total_cat = len(df[df["service_category"] == cat])
        neg_count = len(group)
        neg_share = round(neg_count / total_cat * 100, 1) if total_cat else 0
        if neg_count < 3:
            continue
        issues = detect_issues(group["feedback_text"].tolist())
        action = (
            f"Prioritise resolving {', '.join(issues[:2])} in {cat}."
            if issues else f"Review recent complaints in {cat} for recurring patterns."
        )
        policy = None
        if retrieve_fn:
            try:
                rec_chunks, _ = retrieve_fn(f"{cat} complaints: {' '.join(issues)}", category=cat, top_k=1)
                policy = rec_chunks[0] if rec_chunks else None
            except Exception:
                pass
        recs.append({
            "category":       cat,
            "negative_count": neg_count,
            "negative_share": neg_share,
            "issues":         issues,
            "action":         action,
            "policy":         policy,
        })
    recs.sort(key=lambda r: r["negative_count"], reverse=True)
    return recs


# ══════════════════════════════════════════════════════════════════════════════
#  STREAMLIT APP
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="ZENDS Brand Intelligence", layout="wide")

models, models_ok = None, False
try:
    models = load_models()
    models_ok = True
except Exception as e:
    st.sidebar.error(f"Could not load local models: {e}\nCheck that model/sentiment_model.joblib, "
                     "model/category_model.joblib and text_features.py exist, that "
                     "vaderSentiment is installed, and that scikit-learn matches the version "
                     "used to train the models.")

try:
    _chroma_col  = load_chroma()
    chroma_ok    = True
    chroma_count = _chroma_col.count()
except Exception:
    chroma_ok, chroma_count = False, 0

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Customer Feedback", "Brand Analyst Dashboard"],
)

# ═══════════════════════════════════════════════════════════════════════
# 0) HOME PAGE
# ═══════════════════════════════════════════════════════════════════════
if page == "Home":
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"],
        [data-testid="stAppViewContainer"] p,
        [data-testid="stAppViewContainer"] li,
        [data-testid="stAppViewContainer"] h1,
        [data-testid="stAppViewContainer"] h2,
        [data-testid="stAppViewContainer"] h3 {
            font-family: "Inter", "Segoe UI", sans-serif;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("ZENDS Tele Communications – Brand Intelligence")
    st.subheader("An AI-powered telecom customer support and feedback analysis system")

    st.markdown(
        "ZENDS Communications is a next-generation global telecom and digital services provider "
        "delivering mobile connectivity, broadband, enterprise networking, cloud infrastructure, "
        "IoT, cybersecurity, and digital platforms. ZENDS serves both individual consumers and "
        "enterprise customers across multiple regions, enabling personal communication, business "
        "operations, cloud computing, and smart-city services. ZENDS operates across consumer "
        "telecom, enterprise telecom, cloud infrastructure, smart city and IoT, and digital media "
        "and collaboration. ZENDS follows a service-oriented architecture in which every product "
        "is supported by digital platforms, billing engines, customer portals, and API-based "
        "provisioning systems."
    )

    st.subheader("🚀 Services Provided")
    st.markdown(
        """
- **1. Mobile Connectivity** — voice calling, SMS, 5G mobile data, international roaming, voicemail, SIM and eSIM provisioning, customer support, mobile app management, and plan upgrades.
- **2. Home & Office Internet** — fiber connectivity, router and WiFi equipment, installation, 24×7 technical support, network monitoring, setup guidance, and troubleshooting.
- **3. Business Connectivity** — dedicated bandwidth, MPLS connectivity, SLA-backed uptime, priority troubleshooting, customized network solutions for enterprises, and optional security and monitoring add-ons.
- **4. Cloud & Data Center Services** — virtual machines, file storage, backup and disaster recovery, cloud networking, cloud migration support, API integrations, monitoring, and dedicated enterprise support.
- **5. IoT & Smart Solutions** — sensor connectivity, real-time data processing, device management, analytics, smart city integrations, remote monitoring, reporting dashboards, and predictive maintenance.
        """
    )

    st.divider()
    st.subheader("Navigation")

    col_left, col_right = st.columns(2)

    with col_left:
        with st.container(border=True):
            st.subheader("💬 Customer Feedback")
            st.write(
                "Submit customer experience notes or complaints, detect sentiment and "
                "service category , retrieve matching policy clauses , "
                "and generate  LLM replies grounded in those policies."
            )
            st.caption("Select **Customer Feedback** in the left sidebar to test or log feedback.")

    with col_right:
        with st.container(border=True):
            st.subheader("📊 Brand Analyst Dashboard")
            st.write(
                "Explore sentiment distributions, category-level complaint volume, "
                "prioritised service recommendations, and live 5-second feedback monitoring."
            )
            st.caption("Select **Brand Analyst Dashboard** in the left sidebar to inspect analytics.")

# ═══════════════════════════════════════════════════════════════════════
# 1) CUSTOMER INTERFACE
# ═══════════════════════════════════════════════════════════════════════
elif page == "Customer Feedback":
    st.title("ZENDS Communications – Share your feedback")

    if not models_ok:
        st.error("Models not loaded. Please check the model/ folder.")
        st.stop()

    text = st.text_area("Tell us about your experience or complaint", height=150)

    if st.button("Submit") and text.strip():
        sentiment, confidence, category = analyse(text, models)

        c1, c2 = st.columns(2)
        c1.metric("Sentiment",        sentiment)
        c2.metric("Service category", category)

        if sentiment == "Mixed":
            st.caption(
                "Mixed feedback detected: part of your message is positive and part is a complaint. "
                "The category shown is the one with the complaint."
            )

        chunks, rag_error = [], None
        with st.spinner("Searching policy documents…"):
            chunks, rag_error = retrieve(text, category=category)
        if rag_error:
            st.warning(f"⚠️ Policy search issue: {rag_error}")

        with st.spinner("Generating response…"):
            try:
                reply = build_reply_llm(text, sentiment, category, chunks)
            except Exception as e:
                st.warning(f"Reply generation failed, using template fallback: {e}")
                reply = build_reply(text, sentiment, category, chunks)

        st.subheader("Our response")
        safe_reply = reply.replace("$", r"\$")
        st.info(safe_reply)

        save_log(text, sentiment, category)
        st.success("Your feedback has been recorded. Thank you!")

# ═══════════════════════════════════════════════════════════════════════
# 2) BRAND ANALYST DASHBOARD
# ═══════════════════════════════════════════════════════════════════════
else:
    st.title("Brand Analyst Dashboard")

    if not os.path.exists(HIST_FILE):
        st.warning(f"Historical data not found at {HIST_FILE}. Showing live data only.")
    history  = _safe_read_csv(HIST_FILE, DATA_COLUMNS)
    live     = load_live()
    all_data = pd.concat([history, live[DATA_COLUMNS]], ignore_index=True)

    cats   = sorted(all_data["service_category"].dropna().unique())
    chosen = st.multiselect("Filter service category", cats, default=cats)
    df     = all_data[all_data["service_category"].isin(chosen)]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total feedback", len(df))
    k2.metric("Negative", f"{(df['sentiment'] == 'Negative').mean() * 100:.1f}%" if len(df) else "0.0%")
    k3.metric("Neutral",  f"{(df['sentiment'] == 'Neutral' ).mean() * 100:.1f}%" if len(df) else "0.0%")
    k4.metric("Positive", f"{(df['sentiment'] == 'Positive').mean() * 100:.1f}%" if len(df) else "0.0%")
    k5.metric("Mixed",    f"{(df['sentiment'] == 'Mixed'   ).mean() * 100:.1f}%" if len(df) else "0.0%")

    left, right = st.columns(2)

    left.subheader("Sentiment distribution")
    left.bar_chart(df["sentiment"].value_counts())

    st.subheader("Service category sentiment breakdown")
    breakdown = pd.crosstab(df["service_category"], df["sentiment"])
    st.bar_chart(breakdown)
    st.dataframe(breakdown)

    st.subheader("Recommendations for improving service quality")
    retrieve_fn = retrieve if (chroma_ok and chroma_count > 0) else None
    recs        = build_recommendations(df, retrieve_fn=retrieve_fn)

    if not recs:
        st.write("Not enough negative feedback to analyse yet.")
    for r in recs:
        with st.container(border=True):
            st.markdown(
                f"**{r['category']}** – {r['negative_count']} negative complaints "
                f"({r['negative_share']}% of this category)"
            )
            if r["issues"]:
                st.write("Recurring issues: " + ", ".join(r["issues"]))
            st.write("Recommended action: " + r["action"])
            if r["policy"]:
                st.caption(
                    f"Policy reference ({r['policy']['source']}, p{r['policy']['page']}): "
                    + re.sub(r"^\[.*?\] ", "", r["policy"]["text"])[:250]
                )

    st.subheader("Real-time monitoring of new feedback")

    @st.fragment(run_every=5)
    def live_monitor():
        live_now = load_live()
        if live_now.empty:
            st.write("No live feedback yet. Submit one from the Customer Feedback page.")
            return
        a, b = st.columns(2)
        a.metric("Live submissions", len(live_now))
        recent    = live_now.tail(10)
        neg_count = int((recent["sentiment"] == "Negative").sum())
        b.metric("Negative in last 10", neg_count)
        if neg_count >= 5:
            st.error("⚠️ Alert: High volume of negative messages in recent feedback. Check for a service issue.")
        st.dataframe(recent.iloc[::-1])
        st.caption(f"Last refreshed: {datetime.now().strftime('%H:%M:%S')}")

    live_monitor()
