import os
import re
import json
import traceback
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import streamlit as st
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

from parser import parse_whatsapp

# ==========================================
# 1. PAGE CONFIG & CUSTOM STYLING
# ==========================================
st.set_page_config(
    page_title="ChatPulse AI · WhatsApp Analyzer",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #111827, #161F33);
        border: 1px solid rgba(16, 185, 129, 0.22);
        border-radius: 14px;
        padding: 14px 18px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
    }
    div[data-testid="stMetric"] label {
        color: #9CA3AF !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #F9FAFB !important;
        font-size: 1.55rem !important;
        font-weight: 700 !important;
    }
    div[data-testid="stChatMessage"] {
        background-color: #111827;
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 14px;
        padding: 12px 16px;
        margin-bottom: 0.75rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14), rgba(59, 130, 246, 0.08));
        border: 1px solid rgba(16, 185, 129, 0.28);
        border-radius: 16px;
        padding: 18px 22px;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 800;
        color: #F9FAFB;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        color: #9CA3AF;
        font-size: 0.92rem;
        margin-top: 4px;
        margin-bottom: 0;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. API CLIENT SETUP
# ==========================================
api_key = st.secrets.get("DEEPSEEK_API_KEY", os.environ.get("DEEPSEEK_API_KEY", ""))
if not api_key:
    st.error("Missing `DEEPSEEK_API_KEY`. Add it in Streamlit Cloud Secrets or your environment variables.")
    st.stop()

client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)

# ==========================================
# 3. FAST MULTILINGUAL EMBEDDER & CACHED PARSER
# ==========================================
EMBED_MODEL_NAME = "intfloat/multilingual-e5-small"


@st.cache_resource(show_spinner="Loading fast multilingual search model...")
def get_embedder():
    model = SentenceTransformer(EMBED_MODEL_NAME)
    model.max_seq_length = 96
    return model


def apply_media_safety_net(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    clean_col = (
        df["message"]
        .astype(str)
        .str.replace("[\u200e\u200f\ufeff]", "", regex=True)
        .str.strip()
    )
    extra_media = clean_col.str.match(
        r"^(?:<.*(?:omitted|album message)>|.*omitted|this message was deleted|you deleted this message|null|.*\(file attached\))$",
        case=False,
        na=False
    )
    df["is_media"] = df.get("is_media", False) | extra_media
    return df


@st.cache_data(persist="disk", show_spinner=False)
def parse_chat_cached(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    text = file_bytes.decode("utf-8", errors="replace")
    df = parse_whatsapp(text)
    df = apply_media_safety_net(df)
    if not df.empty:
        df = df.sort_values("timestamp").reset_index(drop=True)
    return df


@st.cache_data(persist="disk", show_spinner=False)
def compute_embeddings_cached(file_bytes: bytes, file_name: str) -> np.ndarray:
    """Lazy-computes embeddings on demand for meaningful text messages (>3 chars) and caches to disk."""
    df = parse_chat_cached(file_bytes, file_name)
    if df.empty:
        return np.empty((0, 384), dtype=np.float32)

    msgs = df["message"].fillna("").astype(str).str.slice(0, 140).tolist()
    senders = df["sender"].fillna("").astype(str).str.slice(0, 20).tolist()
    is_media = df["is_media"].tolist()

    valid_positions = [i for i, m in enumerate(is_media) if not m and len(msgs[i].strip()) > 3]
    context_docs = []
    for i in valid_positions:
        prev_txt = f"{senders[i-1]}: {msgs[i-1][:80]}" if i > 0 and not is_media[i-1] else ""
        curr_txt = f"{senders[i]}: {msgs[i]}"
        next_txt = f"{senders[i+1]}: {msgs[i+1][:80]}" if i + 1 < len(df) and not is_media[i+1] else ""
        joined = " | ".join(p for p in (prev_txt, curr_txt, next_txt) if p)
        context_docs.append("passage: " + joined)

    embedder = get_embedder()
    encoded_valid = embedder.encode(
        context_docs,
        batch_size=256,
        show_progress_bar=False,
        normalize_embeddings=True
    )

    full_matrix = np.zeros((len(df), encoded_valid.shape[1]), dtype=np.float32)
    if valid_positions:
        full_matrix[valid_positions] = encoded_valid
    return full_matrix


# ==========================================
# 4. SIDEBAR CONTROLS & CHAT UPLOAD
# ==========================================
with st.sidebar:
    st.markdown("### 💬 ChatPulse AI")
    uploaded_file = st.file_uploader("Upload WhatsApp `.txt` export", type=["txt"])

    st.divider()
    model_choice = st.selectbox(
        "AI Model Mode",
        options=[
            "⚡ Fast (Flash)",
            "🧠 Smart (Flash + Thinking)",
            "🚀 Deep Pro (V4-Pro + Thinking)"
        ],
        index=1,
        help="Fast = instant stats & charts · Smart = reasoning for slang & subtext · Deep Pro = complex multi-step analysis."
    )

    MODEL_CONFIG = {
        "⚡ Fast (Flash)": {
            "model": "deepseek-flash",
            "extra_body": {"thinking": {"type": "disabled"}}
        },
        "🧠 Smart (Flash + Thinking)": {
            "model": "deepseek-flash",
            "extra_body": {"thinking": {"type": "enabled"}}
        },
        "🚀 Deep Pro (V4-Pro + Thinking)": {
            "model": "deepseek-v4-pro",
            "extra_body": {"thinking": {"type": "enabled"}}
        }
    }
    selected_cfg = MODEL_CONFIG[model_choice]

    table_mode = st.radio(
        "Table Display Mode",
        options=["📱 Mobile-Safe Markdown", "🖥️ Interactive Grid"],
        index=0,
        horizontal=True,
        help="Markdown tables load reliably on phones without DataFrame.js errors."
    )

    with st.expander("📝 Group Nicknames & Slang Glossary", expanded=False):
        chat_glossary = st.text_area(
            "Help the AI understand inside jokes or nicknames:",
            placeholder="e.g.\nDan = @Dan Chan\nms yau = English teacher\nut = uniform test\nsz = Shenzhen trip",
            height=110
        )

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.optimized_draft = ""
        st.rerun()

if not uploaded_file:
    st.markdown("""
    <div class="hero-banner">
        <p class="hero-title">💬 ChatPulse AI · WhatsApp Group Analyzer</p>
        <p class="hero-sub">Upload your exported WhatsApp <code>.txt</code> chat file in the sidebar to explore topics, habits, streaks, and inside jokes.</p>
    </div>
    """, unsafe_allow_html=True)
    st.info("👈 Open the sidebar and upload a WhatsApp `.txt` export to begin.")
    st.stop()

file_bytes = uploaded_file.getvalue()
df = parse_chat_cached(file_bytes, uploaded_file.name)

if df.empty:
    st.error("Could not parse any messages from this file. Make sure it's a standard WhatsApp `.txt` export.")
    st.stop()

# ==========================================
# 5. HERO HEADER & KPI SUMMARY CARDS
# ==========================================
text_df = df[~df["is_media"]]
date_min = df["timestamp"].min()
date_max = df["timestamp"].max()
days_span = max(1, (date_max - date_min).days) if pd.notna(date_min) and pd.notna(date_max) else 1

st.markdown(f"""
<div class="hero-banner">
    <p class="hero-title">💬 {uploaded_file.name.replace('.txt', '')}</p>
    <p class="hero-sub">{date_min.strftime('%b %d, %Y')} → {date_max.strftime('%b %d, %Y')} · Powered by {model_choice}</p>
</div>
""", unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Messages", f"{len(df):,}", f"{len(df)//days_span:,}/day avg")
k2.metric("Text Messages", f"{len(text_df):,}", f"{len(text_df)/max(1,len(df))*100:.1f}% non-media")
k3.metric("Active Members", f"{df['sender'].nunique()}", f"Top: {df['sender'].value_counts().index[0]}")
k4.metric("Media & Stickers", f"{int(df['is_media'].sum()):,}", f"{days_span:,} days tracked")

# ==========================================
# 6. FAST PARALLEL AI HELPER TOOLS
# ==========================================
def semantic_search(query: str, top_k: int = 80, context_window: int = 2) -> pd.DataFrame:
    """Lazy-loads context embeddings on demand and finds top_k semantically similar messages."""
    valid_mask = (~df["is_media"].values) & (df["message"].fillna("").str.strip().str.len().values > 3)
    valid_indices = np.where(valid_mask)[0]
    if len(valid_indices) == 0:
        return pd.DataFrame(columns=list(df.columns) + ["similarity", "context_snippet"])

    with st.spinner("Indexing chat semantics (cached for instant reuse)..."):
        embeddings = compute_embeddings_cached(file_bytes, uploaded_file.name)

    embedder = get_embedder()
    q_vec = embedder.encode(["query: " + query], normalize_embeddings=True)[0]
    sims = embeddings[valid_indices] @ q_vec

    k = min(top_k, len(valid_indices))
    top_local = np.argpartition(-sims, k - 1)[:k]
    top_local = top_local[np.argsort(-sims[top_local])]
    chosen_idx = valid_indices[top_local]

    snippets = []
    for idx in chosen_idx:
        start = max(0, idx - context_window)
        end = min(len(df), idx + context_window + 1)
        lines = []
        for j in range(start, end):
            prefix = ">>> TARGET: " if j == idx else "    "
            lines.append(f"{prefix}[{df.at[j, 'sender']}]: {df.at[j, 'message']}")
        snippets.append("\n".join(lines))

    res = df.iloc[chosen_idx].copy()
    res["similarity"] = sims[top_local]
    res["context_snippet"] = snippets
    return res.reset_index(drop=True)


def llm_judge(snippets: list[str], question: str, batch_size: int = 30) -> list[bool]:
    """Evaluates up to 120 snippets in parallel across threads using non-thinking deepseek-flash."""
    if not snippets:
        return []

    # Hard cap to prevent runaway latency when users ask for "all messages"
    capped = snippets[:120]
    overflow = max(0, len(snippets) - 120)
    batches = [capped[i:i + batch_size] for i in range(0, len(capped), batch_size)]

    def _eval_batch(batch: list[str]) -> list[bool]:
        numbered = "\n---\n".join(f"[{i}] {s}" for i, s in enumerate(batch))
        prompt = (
            f"You are analyzing WhatsApp group chat snippets.\n"
            f"Criterion: {question}\n\n"
            f"Evaluate ONLY the line marked '>>> TARGET:' in each numbered snippet (using surrounding lines for context).\n"
            f"Return a JSON object with a single key 'matches' containing a boolean list of exact length {len(batch)}.\n\n"
            f"{numbered}"
        )
        try:
            resp = client.chat.completions.create(
                model="deepseek-flash",
                response_format={"type": "json_object"},
                extra_body={"thinking": {"type": "disabled"}},
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0
            )
            parsed = json.loads(resp.choices[0].message.content)
            flags = parsed.get("matches", [])
            if len(flags) != len(batch):
                flags = (flags + [False] * len(batch))[:len(batch)]
            return [bool(x) for x in flags]
        except Exception:
            return [False] * len(batch)

    with ThreadPoolExecutor(max_workers=4) as pool:
        batch_results = list(pool.map(_eval_batch, batches))

    return [flag for sub in batch_results for flag in sub] + ([False] * overflow)


def discover_topics(n_topics: int = 8) -> pd.DataFrame:
    """Clusters 20-minute conversation threads via LDA and labels all clusters in parallel."""
    clean_df = df[~df["is_media"]].copy().sort_values("timestamp").reset_index(drop=True)
    if clean_df.empty:
        return pd.DataFrame()

    clean_df["clean_text"] = (
        clean_df["message"]
        .astype(str)
        .str.replace(r"\b\d{1,2}:\d{2}\s*(?:am|pm)?\b", "", case=False, regex=True)
        .str.replace(r"\b(?:omitted|sticker|image|gif|video|audio|deleted|forwarded)\b", "", case=False, regex=True)
        .str.strip()
    )
    clean_df = clean_df[clean_df["clean_text"].str.len() > 1].reset_index(drop=True)

    gaps = clean_df["timestamp"].diff().dt.total_seconds().fillna(0)
    clean_df["block_id"] = (gaps > 1200).cumsum()

    blocks = (
        clean_df.groupby("block_id")
        .agg(
            msg_count=("clean_text", "count"),
            doc=("clean_text", lambda s: " ".join(s)),
            sample=("message", lambda s: " | ".join(s.head(3).astype(str)))
        )
        .reset_index()
    )
    blocks = blocks[blocks["msg_count"] >= 4].reset_index(drop=True)
    if len(blocks) < n_topics:
        n_topics = max(2, len(blocks))

    extra_stops = {
        "like", "just", "bro", "dont", "know", "think", "need", "did", "say",
        "wait", "going", "got", "im", "ur", "u", "lol", "lmao", "fr", "lowk",
        "shi", "ts", "oh", "yes", "yeah", "yea", "nah", "ok", "yo", "good",
        "said", "thing", "pm", "am", "gng", "ahh", "hai", "lor", "mai"
    }
    vec = CountVectorizer(max_df=0.70, min_df=3, stop_words="english")
    dtm = vec.fit_transform(blocks["doc"])
    vocab = np.array(vec.get_feature_names_out())
    keep_cols = [i for i, w in enumerate(vocab) if w not in extra_stops and not w.isdigit()]
    dtm = dtm[:, keep_cols]

    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
    topic_probs = lda.fit_transform(dtm)
    blocks["topic_id"] = topic_probs.argmax(axis=1)
    blocks["topic_conf"] = topic_probs.max(axis=1)

    total_blocks = len(blocks)
    tasks = []
    for tid in range(n_topics):
        sub = blocks[blocks["topic_id"] == tid].sort_values("topic_conf", ascending=False)
        if not sub.empty:
            tasks.append((tid, sub))

    def _label_cluster(item):
        tid, sub = item
        top_docs = "\n---\n".join(sub["doc"].head(6).str.slice(0, 400).tolist())
        prompt = (
            "Read these 6 sample WhatsApp group chat conversation blocks from the same topic cluster "
            "(the group uses English and occasional Cantonese Romanization like tmr=tomorrow, ut=uniform test, syl=syllabus).\n"
            "Return JSON with keys 'title' (a crisp 3-5 word topic name) and 'summary' (one short sentence describing what they discuss).\n\n"
            f"{top_docs}"
        )
        resp = client.chat.completions.create(
            model="deepseek-flash",
            response_format={"type": "json_object"},
            extra_body={"thinking": {"type": "disabled"}},
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2
        )
        meta = json.loads(resp.choices[0].message.content)
        return {
            "Topic Title": meta.get("title", f"Topic {tid + 1}"),
            "Summary": meta.get("summary", ""),
            "Conversations": len(sub),
            "Share (%)": round(len(sub) / total_blocks * 100, 2),
            "Sample Thread": sub["sample"].iloc[0][:140]
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(_label_cluster, tasks))

    return pd.DataFrame(rows).sort_values("Conversations", ascending=False).reset_index(drop=True)


def improve_user_prompt(rough_prompt: str, df: pd.DataFrame, glossary: str) -> str:
    """Rewrites a casual user query into a crisp, high-signal analytical prompt for ChatPulse AI."""
    senders_list = ", ".join(df["sender"].value_counts().head(12).index.tolist())
    glossary_note = f"\nGroup glossary/nicknames: {glossary.strip()}" if glossary.strip() else ""
    meta_prompt = (
        "You are a prompt engineer for a WhatsApp Group Chat Data Analyzer (powered by Python/Pandas + multilingual semantic search + LLM context judge).\n"
        f"Chat members include: {senders_list}.{glossary_note}\n\n"
        "Rewrite the user's rough question into a clear, specific, high-performing prompt that:\n"
        "1. Specifies exact metrics, rankings, time windows, or chart types (e.g. bar chart, heatmap, leaderboard table).\n"
        "2. Includes concrete multilingual/Cantonese Romanization/teen slang examples if the query is about behavior, emotion, or subtext.\n"
        "3. Keeps scope fast and focused (e.g. asks for top 5–10 results or top sample quotes rather than exhaustive scans).\n"
        "4. Excludes media/stickers unless explicitly requested.\n\n"
        f"User's rough prompt: {rough_prompt}\n\n"
        "Return ONLY the improved prompt text—no quotes, no preamble, no explanation."
    )
    resp = client.chat.completions.create(
        model="deepseek-flash",
        extra_body={"thinking": {"type": "disabled"}},
        messages=[{"role": "user", "content": meta_prompt}],
        temperature=0.3
    )
    return (resp.choices[0].message.content or rough_prompt).strip()


# ==========================================
# 7. SYSTEM PROMPT BUILDER
# ==========================================
def build_system_prompt(df: pd.DataFrame, glossary: str) -> str:
    senders = df["sender"].value_counts().head(20).to_dict()
    sample_rows = df[~df["is_media"]].head(5)[["timestamp", "sender", "message"]].to_dict(orient="records")
    glossary_section = f"\n### Group Nicknames & Slang Glossary\n{glossary.strip()}\n" if glossary.strip() else ""

    return f"""You are an expert Python data analyst analyzing a WhatsApp group chat DataFrame named `df`.

### DataFrame Schema & Stats
- Total rows: {len(df)} | Non-media rows: {int((~df['is_media']).sum())}
- Columns: `timestamp` (datetime64), `sender` (str), `message` (str), `is_media` (bool)
- Top senders (message counts): {senders}
- Sample rows: {sample_rows}
{glossary_section}
### Available Pre-Loaded Objects & Helper Tools
You do NOT need to import `pd`, `np`, `px`, `go`, `plt`, `client`, `semantic_search`, `llm_judge`, or `discover_topics`—they are already in your execution environment:
1. `semantic_search(query: str, top_k: int = 80, context_window: int = 2) -> pd.DataFrame`
   - Searches non-media messages using multilingual context embeddings and returns a DataFrame with `similarity` and `context_snippet` (where the target message is marked with `>>> TARGET:`).
2. `llm_judge(snippets: list[str], question: str) -> list[bool]`
   - Evaluates a list of `context_snippet` strings against a specific criterion on the `>>> TARGET:` line and returns a boolean list of the exact same length (capped at 120 items for speed).
3. `discover_topics(n_topics: int = 8) -> pd.DataFrame`
   - Automatically clusters 20-minute conversation threads and uses DeepSeek to name and summarize the top topics with percentage shares.

### Strict Rules for Writing Python Code
1. **Output Format:** Return ONLY a single valid ```python ... ``` code block, followed by a brief 1–2 sentence takeaway outside the code block.
2. **Assign Final Output to `result`:**
   - Assign your final table (`pd.DataFrame` or `pd.Series`), Plotly chart (`go.Figure`), or Matplotlib figure (`plt.Figure`) to a variable named `result`.
   - For Plotly figures, always set `template="plotly_dark"` and clean titles/margins.
3. **Exclude Media by Default:**
   - Unless the user explicitly asks about photos, stickers, or media, ALWAYS filter `df = df[~df['is_media']].copy()` before calculating streaks, message counts, or word frequencies.
4. **Nuanced / Subtext / Slang Queries (Fast Hybrid Search + Judge):**
   - Never rely solely on literal keyword matching or raw `semantic_search` counts for behavioral/subtext questions.
   - Brainstorm at most **3 concrete phrases** people actually text, run `semantic_search(..., top_k=50)` for each, deduplicate by timestamp + sender + message, **cap at 100 candidates (`candidates = candidates.head(100)`)**, filter with `matches = llm_judge(candidates['context_snippet'].tolist(), "...")`, and slice `candidates[matches]`.
5. **Topic Discovery Queries:**
   - If the user asks what the most discussed topics or themes are, simply call `result = discover_topics(n_topics=8)`.
6. **Calling `client` Directly:**
   - If you ever call `client.chat.completions.create(...)`, ALWAYS use `model="deepseek-flash"` (never `deepseek-chat`, which is retired) and NEVER wrap it in a silent `try/except` fallback.
"""


# ==========================================
# 8. TABLE & CHART RENDERER
# ==========================================
def render_output(obj, table_mode: str):
    if obj is None:
        return
    if isinstance(obj, go.Figure):
        st.plotly_chart(obj, use_container_width=True)
    elif isinstance(obj, plt.Figure):
        st.pyplot(obj)
    elif isinstance(obj, (pd.DataFrame, pd.Series)):
        if isinstance(obj, pd.Series):
            obj = obj.reset_index()
        if obj.empty:
            st.warning("No matching messages found for this query.")
        elif table_mode == "📱 Mobile-Safe Markdown":
            st.markdown(obj.to_markdown(index=False))
        else:
            st.dataframe(obj, use_container_width=True)
    else:
        st.write(obj)


# ==========================================
# 9. QUICK STARTER PILLS, PROMPT IMPROVER & CHAT HISTORY
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "optimized_draft" not in st.session_state:
    st.session_state.optimized_draft = ""

STARTER_PROMPTS = [
    "🔥 Top 8 most discussed topics with % share",
    "📊 Message volume over time by top 5 members",
    "🏆 Longest consecutive text streak without interruption",
    "⏰ Heatmap of active hours vs days of the week",
    "😴 Who procrastinates or makes the most excuses?"
]

st.markdown("**✨ Quick Prompts:**")
picked_pill = st.pills(
    "Quick Prompts",
    options=STARTER_PROMPTS,
    label_visibility="collapsed"
)

# Prompt Optimizer Studio
run_optimized_prompt = None
with st.expander("🪄 Prompt Optimizer — Turn a rough idea into a high-accuracy prompt", expanded=False):
    draft_input = st.text_input(
        "Type a rough idea (or leave blank to refine your last message):",
        placeholder="e.g. who complains about school or teachers the most",
        key="rough_prompt_box"
    )
    col_opt1, col_opt2 = st.columns([1, 1])
    with col_opt1:
        if st.button("✨ Improve Prompt", use_container_width=True):
            source_text = draft_input.strip()
            if not source_text:
                # Fallback to most recent user message if box is blank
                user_msgs = [m["text"] for m in st.session_state.messages if m["role"] == "user" and m.get("text")]
                source_text = user_msgs[-1] if user_msgs else ""
            if not source_text:
                st.warning("Type a rough prompt above first!")
            else:
                with st.spinner("Optimizing prompt for multilingual & statistical precision..."):
                    st.session_state.optimized_draft = improve_user_prompt(source_text, df, chat_glossary)

    if st.session_state.optimized_draft:
        edited_optimized = st.text_area(
            "Optimized Prompt (editable):",
            value=st.session_state.optimized_draft,
            height=95
        )
        with col_opt2:
            if st.button("🚀 Run Optimized Prompt", type="primary", use_container_width=True):
                run_optimized_prompt = edited_optimized.strip()
                st.session_state.optimized_draft = ""

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("text"):
            st.markdown(msg["text"])
        if msg.get("output") is not None:
            render_output(msg["output"], table_mode)
        if msg.get("code"):
            with st.expander("View generated Python code"):
                st.code(msg["code"], language="python")

# ==========================================
# 10. CHAT INPUT & EXECUTION PIPELINE
# ==========================================
typed_prompt = st.chat_input("Ask anything about your group chat...")
user_prompt = typed_prompt or picked_pill or run_optimized_prompt

if user_prompt:
    clean_prompt = re.sub(r"^[^\w\s]+\s*", "", user_prompt).strip()

    st.session_state.messages.append({"role": "user", "text": clean_prompt})
    with st.chat_message("user"):
        st.markdown(clean_prompt)

    with st.chat_message("assistant"):
        with st.spinner(f"Analyzing with {model_choice}..."):
            sys_prompt = build_system_prompt(df, chat_glossary)
            chat_messages = [{"role": "system", "content": sys_prompt}]

            for prev in st.session_state.messages[-6:]:
                if prev.get("text"):
                    chat_messages.append({"role": prev["role"], "content": prev["text"]})

            code_str = ""
            summary_text = ""
            final_result = None
            last_error = None

            for attempt in range(2):
                try:
                    resp = client.chat.completions.create(
                        model=selected_cfg["model"],
                        messages=chat_messages,
                        extra_body=selected_cfg["extra_body"]
                    )
                    raw_reply = resp.choices[0].message.content or ""

                    code_match = re.search(r"```python\s*(.*?)```", raw_reply, re.DOTALL)
                    if not code_match:
                        summary_text = raw_reply.strip()
                        break

                    code_str = code_match.group(1).strip()
                    summary_text = re.sub(r"```python.*?```", "", raw_reply, flags=re.DOTALL).strip()

                    exec_env = {
                        "df": df.copy(),
                        "pd": pd,
                        "np": np,
                        "px": px,
                        "go": go,
                        "plt": plt,
                        "client": client,
                        "semantic_search": semantic_search,
                        "llm_judge": llm_judge,
                        "discover_topics": discover_topics
                    }
                    exec(code_str, exec_env)
                    final_result = exec_env.get("result", None)
                    last_error = None
                    break

                except Exception:
                    last_error = traceback.format_exc()
                    if attempt == 0:
                        chat_messages.append({"role": "assistant", "content": f"```python\n{code_str}\n```"})
                        chat_messages.append({
                            "role": "user",
                            "content": f"Your Python code raised an error:\n```\n{last_error}\n```\nFix the bug and return the corrected ```python``` block."
                        })

            if last_error:
                st.error("Execution error after retry:")
                st.code(last_error)
            else:
                if summary_text:
                    st.markdown(summary_text)
                if final_result is not None:
                    render_output(final_result, table_mode)
                if code_str:
                    with st.expander("View generated Python code"):
                        st.code(code_str, language="python")

                st.session_state.messages.append({
                    "role": "assistant",
                    "text": summary_text,
                    "output": final_result,
                    "code": code_str
                })
