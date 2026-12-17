"""
CovidCare: a COVID-19 help chatbot (Groq + LangChain + Streamlit)
Run:  streamlit run app.py
Key:  set GROQ_API_KEY in .env, in .streamlit/secrets.toml, or paste it in the sidebar.
General information only. Not a substitute for a doctor.
"""

import os

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

load_dotenv()

# ───────────────────────── Page setup ─────────────────────────
st.set_page_config(page_title="CovidCare", page_icon="🩺", layout="centered")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=DM+Sans:wght@400;600&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .hero {
        background: linear-gradient(135deg, #12151C 0%, #1C2130 100%);
        border-radius: 20px; padding: 28px 32px; margin-bottom: 18px;
        border: 1px solid #2A3142;
    }
    .hero h1 {
        font-family: 'Space Grotesk', sans-serif; color: #F3EFE6;
        font-size: 2.2rem; margin: 0;
    }
    .hero h1 span { color: #F2A541; }
    .hero p { color: #A9B1C2; margin: 6px 0 0; font-size: 1.02rem; }
    .warn {
        background: #FBE9E7; color: #8E2B2B; border-radius: 12px;
        padding: 10px 16px; font-size: 0.92rem; margin-bottom: 14px;
    }
    .stChatMessage { border-radius: 16px; }
    div[data-testid="stSidebar"] { background: #F5F1E8; }
    .stButton > button {
        border-radius: 999px; border: 1px solid #E2DCCD;
        background: #FFFDF7; color: #1A1D26;
    }
    .stButton > button:hover { border-color: #F2A541; color: #9A5A00; }
    </style>
    """,
    unsafe_allow_html=True,
)

def default_key() -> str:
    """Read the key from .env first, then .streamlit/secrets.toml."""
    if os.getenv("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"]
    try:
        return st.secrets.get("GROQ_API_KEY", "")
    except Exception:  # no secrets file
        return ""


# ───────────────────────── Sidebar ─────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    # api_key = st.text_input(
    #     "Groq API key",
    #     type="password",
    #     value=default_key(),
    #     help="Free key at console.groq.com",
    # )
    model = st.selectbox(
        "Model",
        ["openai/gpt-oss-120b", "meta-llama/llama-prompt-guard-2-22m"],
        help="Model names change. Check the Groq console if one stops working.",
    )
    audience = st.radio("Explain for", ["Adult", "Elderly person", "Child"], horizontal=False)
    temperature = st.slider("Temperature (spice dial)", 0.0, 1.0, 0.2, 0.1,
                            help="Keep it low for health facts.")
    memory_turns = st.slider("Memory (last N turns)", 1, 10, 5)
    st.divider()
    if st.button("🧹 Clear chat", use_container_width=True):
        st.session_state.history = []
        st.rerun()
    st.caption("🚑 Emergency? Call your local emergency number (108 / 112 in India).")

# ───────────────────────── Header ─────────────────────────
st.markdown(
    """
    <div class="hero">
      <h1>🩺 Covid<span>Care</span></h1>
      <p>Ask about COVID-19 symptoms, testing, isolation and prevention.</p>
    </div>
    <div class="warn">⚠️ General information only. CovidCare does not diagnose. Please see a doctor for medical advice.</div>
    """,
    unsafe_allow_html=True,
)

# ───────────────────────── Chain ─────────────────────────
SYSTEM_PROMPT = """You are CovidCare, a kind and calm COVID-19 help assistant.
You are talking to: {audience}. Use words they understand.
Rules:
- Give general information only. Never diagnose.
- Never suggest medicines or doses.
- Simple language, under 120 words, short bullet points when helpful.
- If someone mentions trouble breathing, chest pain, bluish lips or confusion,
  tell them to get emergency care immediately.
- If you are not sure, say: "Please ask a doctor."
"""


@st.cache_resource(show_spinner=False)
def build_chain(key: str, model_name: str, temp: float):
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ])
    llm = ChatGroq(model=model_name, temperature=temp, api_key=key)
    return prompt | llm | StrOutputParser()


# ───────────────────────── Chat state ─────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

AVATARS = {"user": "🧑", "assistant": "🩺"}

for msg in st.session_state.history:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role, avatar=AVATARS[role]):
        st.markdown(msg.content)

# Quick-start questions (only on an empty chat)
clicked = None
if not st.session_state.history:
    st.markdown("**Try asking:**")
    cols = st.columns(2)
    starters = [
        "What are common COVID-19 symptoms?",
        "When should I see a doctor?",
        "How can I protect my elderly parents?",
        "How does handwashing help?",
    ]
    for i, q in enumerate(starters):
        if cols[i % 2].button(q, key=f"starter_{i}", use_container_width=True):
            clicked = q

question = st.chat_input("Type your question…") or clicked

# ───────────────────────── Answer ─────────────────────────
if question:
    if not api_key:
        st.error("Please add your Groq API key in the sidebar.")
        st.stop()

    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)

    chain = build_chain(api_key, model, temperature)
    recent = st.session_state.history[-2 * memory_turns:]   # context engineering

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            answer = st.write_stream(
                chain.stream({"history": recent, "question": question,
                              "audience": audience.lower()})
            )
        except Exception as e:  # bad key, retired model, network
            st.error(f"Something went wrong: {e}")
            st.stop()

    st.session_state.history += [HumanMessage(question), AIMessage(answer)]
    if clicked:
        st.rerun()
