import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import matplotlib.pyplot as plt
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from parser import parse_whatsapp

# 1. Page Config & Custom CSS
st.set_page_config(page_title="ChatPulse AI", page_icon="💬", layout="wide")
pio.templates.default = "plotly_dark"  # Match dark mode by default

st.markdown("""
    <style>
    .block-container { padding-top: 2rem; }
    div[data-testid="stMetric"] {
        background-color: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 12px 16px;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# 2. Initialize DeepSeek Client
api_key = st.secrets.get("DEEPSEEK_API_KEY", os.getenv("DEEPSEEK_API_KEY", ""))
client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

# 3. Cached Embedding Model & Disk-Persisted Data Loaders
@st.cache_resource
def get_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_data(persist="disk")
def load_data(file_bytes: bytes) -> pd.DataFrame:
    return parse_whatsapp(file_bytes.decode("utf-8"))

@st.cache_data(persist="disk")
def compute_embeddings(messages: list[str]) -> np.ndarray:
    model = get_embedder()
    return model.encode(messages, normalize_embeddings=True, show_progress_bar=False)

# 4. Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

# 5. Sidebar: Upload & Metrics
with st.sidebar:
    st.title("💬 ChatPulse AI")
    st.caption("Upload an exported WhatsApp `.txt` chat and ask anything.")

    uploaded_file = st.file_uploader(
        "Upload WhatsApp .txt file",
        type="txt",
        label_visibility="collapsed"
    )

    if uploaded_file:
        df = load_data(uploaded_file.getvalue())

        if not df.empty:
            with st.spinner("Loading chat semantics..."):
                clean_texts = df["message"].fillna("").astype(str).tolist()
                embeddings = compute_embeddings(clean_texts)

        st.divider()
        col1, col2 = st.columns(2)
        col1.metric("Messages", f"{len(df):,}")
        col2.metric("Members", df["sender"].nunique())

        if not df.empty and df["timestamp"].notna().any():
            date_span = (df["timestamp"].max() - df["timestamp"].min()).days
            st.metric("Chat Span", f"{date_span:,} days")

        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

# 6. Empty State Guard
if not uploaded_file:
    st.markdown("### 👋 Welcome to ChatPulse AI")
    st.info("👈 Upload an exported WhatsApp `.txt` file in the sidebar to start analyzing.")
    st.stop()

if df.empty:
    st.error("Could not parse any messages from this file. Check that it is a valid WhatsApp `.txt` export.")
    st.stop()

# 7. Helper Tools Exposed to AI-Generated Code
def semantic_search(query: str, top_k: int = 100) -> pd.DataFrame:
    """Finds top_k messages closest in meaning to `query` and attaches surrounding conversation context."""
    model = get_embedder()
    q_vec = model.encode([query], normalize_embeddings=True)[0]
    scores = embeddings @ q_vec
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        start = max(0, idx - 2)
        end = min(len(df), idx + 3)
        snippet = "\n".join(
            f"[{r.timestamp}] {r.sender}: {r.message}"
            for _, r in df.iloc[start:end].iterrows()
        )
        results.append({
            "index": int(idx),
            "sender": df.iloc[idx]["sender"],
            "message": df.iloc[idx]["message"],
            "timestamp": df.iloc[idx]["timestamp"],
            "similarity": float(scores[idx]),
            "context_window": snippet
        })
    return pd.DataFrame(results)

def llm_judge(snippets: list[str], question: str) -> list[bool]:
    """Uses DeepSeek in JSON mode to classify conversation snippets against a nuanced rule."""
    if not snippets:
        return []

    verdicts = []
    for i in range(0, len(snippets), 25):
        batch = snippets[i:i + 25]
        numbered = "\n---\n".join(f"ID {j}:\n{text}" for j, text in enumerate(batch))

        resp = client.chat.completions.create(
            model="deepseek-chat",
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise conversation analyst. Evaluate each numbered chat snippet "
                        "against the user's criteria, paying close attention to who is speaking and who is "
                        "being addressed across the surrounding messages. Return ONLY a JSON object with a "
                        "boolean list: {\"matches\": [true, false, ...]} matching the exact order and count of snippets."
                    )
                },
                {
                    "role": "user",
                    "content": f"Criteria: {question}\n\nSnippets:\n{numbered}"
                }
            ],
            temperature=0.0
        )
        parsed = json.loads(resp.choices[0].message.content)
        batch_matches = parsed.get("matches", [False] * len(batch))
        if len(batch_matches) < len(batch):
            batch_matches.extend([False] * (len(batch) - len(batch_matches)))
        verdicts.extend(batch_matches[:len(batch)])

    return verdicts

# 8. Starter Suggestion Buttons
selected_prompt = None
if len(st.session_state.messages) == 0:
    st.markdown("#### ✨ Try a quick analysis:")
    cols = st.columns(3)
    suggestions = [
        "Who are the top 5 most active members and their % share?",
        "Create an interactive 24-hour activity heatmap by day of the week",
        "Plot monthly message volume over time for the top 5 members"
    ]
    for i, suggestion in enumerate(suggestions):
        if cols[i].button(suggestion, use_container_width=True):
            selected_prompt = suggestion

# 9. Render Chat History
for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg.get("text"):
            st.write(msg["text"])
        if msg.get("dataframe") is not None:
            st.dataframe(msg["dataframe"], width="stretch")
        if msg.get("plotly_fig") is not None:
            st.plotly_chart(msg["plotly_fig"], width="stretch", key=f"hist_chart_{idx}")
        if msg.get("code"):
            with st.expander("View generated Python code"):
                st.code(msg["code"], language="python")

# 10. System Prompt Builder
def build_system_prompt(dataframe: pd.DataFrame) -> str:
    schema_info = f"""
Columns & Types:
{dataframe.dtypes.to_string()}

Total Rows: {len(dataframe)}
Unique Senders ({dataframe['sender'].nunique()}): {list(dataframe['sender'].unique()[:12])}
Sample Rows:
{dataframe.head(3).to_string()}
"""
    return f"""
You are an expert Python data scientist and NLP engineer analyzing a WhatsApp group chat dataset.
You have access to a pre-loaded pandas DataFrame named `df` with the following schema:
{schema_info}

### Data Dictionary & Assumptions
- `timestamp` (datetime64[ns]): Chronological time of the message. Always sort by `timestamp` and drop `NaT` rows before doing time-series or row-shift operations.
- `sender` (str): Name or phone number of the sender.
- `message` (str): Raw message text.
- `is_media` (bool): True if the message is a media placeholder (e.g., '<Media omitted>', 'image omitted', 'sticker omitted', 'video omitted', 'audio omitted', 'GIF omitted').

### Semantic & Subtext Analysis Tools (Pre-loaded in Environment)
You have two pre-loaded helper functions for queries involving sarcasm, teasing, implications, inside jokes, topics, or resolving who a message is aimed at:
1. `semantic_search(query: str, top_k: int = 100) -> pd.DataFrame`: Returns the top_k semantically closest messages with columns `['index', 'sender', 'message', 'timestamp', 'similarity', 'context_window']` (where `context_window` includes 2 messages before and after for context).
2. `llm_judge(snippets: list[str], question: str) -> list[bool]`: Evaluates a list of `context_window` strings against a plain-English `question` and returns a boolean list of True/False matches.
- **Workflow for nuanced/implied queries:** First use `semantic_search()` to narrow down candidate messages to ~60–150 rows, then pass their `context_window` column into `llm_judge()` to verify and count true matches accurately.

### Strict Coding Rules
1. **Output Format:** Output ONLY valid, executable Python code. Do NOT include markdown code blocks (no ```python or ```), comments outside the code, or conversational text.
2. **Return Values:** Store your final text summary, number, or summary DataFrame in a variable named `result`. Never leave `result` undefined.
3. **Interactive Charts (Plotly):** Whenever the user asks for a plot, graph, heatmap, or chart:
   - Use `plotly.express` (`px`) or `plotly.graph_objects` (`go`), which are pre-imported. Do NOT use `matplotlib` or call `fig.show()`.
   - Store the Plotly figure object in a variable named `fig`.
   - Style it cleanly for dark mode: pass `template="plotly_dark"` and call `fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")` so the chart background blends seamlessly into the app.
   - Include informative `hover_data` or custom hover templates so hovering over points reveals useful details (dates, senders, counts).
4. **Performance:** Prefer vectorized `pandas` and `numpy` operations over slow Python `for` loops across rows.

### Domain-Specific Data Science Rules
- **Text & NLP Filtering:** Whenever analyzing words, vocabulary, message length, or sentiment, ALWAYS filter out media rows first (`d = df[~df['is_media']].copy()`). Also strip invisible Unicode markers like `\\u200e` and URLs (`http[s]?://\\S+`).
- **Stopwords & Counts:** When finding top words, slang, or signature vocabulary (e.g., TF-IDF), ALWAYS remove standard English stopwords (using `sklearn.feature_extraction.text.ENGLISH_STOP_WORDS`). If filtering by raw word frequency, compute raw counts with `CountVectorizer`—never sum normalized TF-IDF float scores to get word counts.
- **Conversation & Time-Delta Logic:** When calculating reply times, double-texts, or conversation starters, sort by `timestamp` first, use `.shift()` / `.diff()`, and use `.median()` rather than `.mean()` for response times so overnight sleep gaps do not skew results.
- **Network Graphs:** When using `networkx` to model interactions or replies, always weight edges by interaction count (`G[u][v]['weight'] += 1`) and pass `weight='weight'` into centrality metrics like `nx.pagerank()`.
- **Circular Time Math:** When analyzing sleep schedules or quietest hours across midnight, use circular/modular 24-hour wrap-around logic rather than linear min/max hour averages.

- **Calling `client` inside generated code:** Whenever you call `client.chat.completions.create(...)` inside generated Python code (e.g., to summarize or label clusters), ALWAYS use `model="deepseek-flash"` (never use `deepseek-chat`, which is retired). Do NOT wrap the API call in a silent `try/except` that falls back to raw keywords.
- **Topic Modeling & Clustering:** Before running TF-IDF, LDA, or K-Means, ALWAYS drop `df['is_media']` AND filter out messages containing `omitted`, `sticker`, `image`, `gif`, `video`, `audio`, `deleted`, or `forwarded`, and strip timestamps/numbers via regex.
"""

def clean_code_output(raw_text: str) -> str:
    code = raw_text.strip()
    if code.startswith("```python"):
        code = code[len("```python"):]
    elif code.startswith("```"):
        code = code[len("```"):]
    if code.endswith("```"):
        code = code[:-3]
    return code.strip()

# 11. Chat Input & Execution Pipeline (with 1-step self-healing retry)
user_query = st.chat_input("Ask anything about your group chat...") or selected_prompt

if user_query:
    if not api_key:
        st.error("Missing DeepSeek API key! Add `DEEPSEEK_API_KEY` to `.streamlit/secrets.toml`.")
        st.stop()

    st.session_state.messages.append({"role": "user", "text": user_query})
    with st.chat_message("user"):
        st.write(user_query)

    system_prompt = build_system_prompt(df)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing chat data..."):
            chat_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_query}
            ]

            response = client.chat.completions.create(
                model="deepseek-v4-pro",
                messages=chat_messages,
                reasoning_effort="high"
            )
            code = clean_code_output(response.choices[0].message.content)

            success = False
            last_error = None

            for attempt in range(2):
                exec_env = {
                    "df": df.copy(),
                    "pd": pd,
                    "np": np,
                    "px": px,
                    "go": go,
                    "plt": plt,
                    "client": client,
                    "semantic_search": semantic_search,
                    "llm_judge": llm_judge
                }
                try:
                    exec(code, exec_env, exec_env)
                    success = True
                    break
                except Exception as e:
                    last_error = str(e)
                    if attempt == 0:
                        chat_messages.append({"role": "assistant", "content": code})
                        chat_messages.append({
                            "role": "user",
                            "content": f"The code failed with this error:\n{last_error}\nFix the bug and output ONLY valid Python code."
                        })
                        retry_resp = client.chat.completions.create(
                            model="deepseek-chat",
                            messages=chat_messages,
                            temperature=0.1
                        )
                        code = clean_code_output(retry_resp.choices[0].message.content)

            if success:
                res = exec_env.get("result")
                fig = exec_env.get("fig")
                msg_record = {"role": "assistant", "code": code}

                if isinstance(res, (pd.DataFrame, pd.Series)):
                    st.dataframe(res, width="stretch")
                    msg_record["dataframe"] = res
                elif res is not None:
                    st.write(res)
                    msg_record["text"] = str(res)

                if fig is not None and isinstance(fig, go.Figure):
                    st.plotly_chart(fig, width="stretch", key=f"new_chart_{len(st.session_state.messages)}")
                    msg_record["plotly_fig"] = fig

                with st.expander("View generated Python code"):
                    st.code(code, language="python")

                st.session_state.messages.append(msg_record)
            else:
                st.error(f"Code execution failed after retry: {last_error}")
                with st.expander("View failed Python code"):
                    st.code(code, language="python")
