
"""
Health Assistant: COVID-19 Help Chatbot
Powered by Groq + LangChain + Streamlit

Run:
    streamlit run app.py

API key:
    .streamlit/secrets.toml

General information only. Not a substitute for a doctor.
"""

import os
import streamlit as st

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq


# --------------------------------------------------
# ENVIRONMENT AND API KEY
# --------------------------------------------------

load_dotenv()


def get_groq_api_key():

    # First priority: Environment variable / .env
    api_key = os.getenv("GROQ_API_KEY")

    if api_key:
        return api_key

    # Second priority: Streamlit secrets
    try:
        return st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        return ""


api_key = get_groq_api_key()

if not api_key:
    st.error(
        "GROQ_API_KEY not found. "
        "Please configure .streamlit/secrets.toml."
    )
    st.stop()


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Health Assistant",
    page_icon="🩺",
    layout="centered"
)


# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

with st.sidebar:

    st.header("⚙️ Settings")

    model = st.selectbox(
        "Model",
        [
            "openai/gpt-oss-120b"
        ]
    )

    audience = st.radio(
        "Explain for",
        ["Adult", "Elderly person", "Child"]
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.1
    )

    memory_turns = st.slider(
        "Memory (last N turns)",
        min_value=1,
        max_value=10,
        value=5
    )

    st.divider()

    if st.button("🧹 Clear chat", use_container_width=True):
        st.session_state.history = []
        st.rerun()

    st.caption("🚑 Emergency? Call 112 in India.")


# --------------------------------------------------
# MAIN HEADING
# --------------------------------------------------

st.title("🩺 Health Assistant")

st.caption(
    "Ask questions about COVID-19 symptoms, "
    "testing, isolation and prevention."
)

st.warning(
    "General information only. "
    "This chatbot does not diagnose or replace medical advice."
)


# --------------------------------------------------
# SYSTEM PROMPT
# --------------------------------------------------

SYSTEM_PROMPT = """
You are a kind and calm COVID-19 health assistant.

You are talking to: {audience}.
Use words they understand.

Rules:

- Give general information only.
- Never diagnose a person.
- Never prescribe medicines or doses.
- Use simple language.
- Keep answers under 120 words.
- Use short bullet points when helpful.
- If someone mentions trouble breathing,
  chest pain, bluish lips or confusion,
  tell them to seek emergency care immediately.
- If you are not sure, say:
  "Please ask a doctor."
- Do not claim to replace a healthcare professional.
"""


# --------------------------------------------------
# BUILD LANGCHAIN CHAIN
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def build_chain(key, model_name, temp):

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),

            MessagesPlaceholder(
                variable_name="history"
            ),

            ("human", "{question}")
        ]
    )

    llm = ChatGroq(
        model=model_name,
        temperature=temp,
        api_key=key
    )

    return prompt | llm | StrOutputParser()


# --------------------------------------------------
# CHAT STATE
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []


AVATARS = {
    "user": "🧑",
    "assistant": "🩺"
}


# --------------------------------------------------
# DISPLAY PREVIOUS CHAT
# --------------------------------------------------

for msg in st.session_state.history:

    role = (
        "user"
        if isinstance(msg, HumanMessage)
        else "assistant"
    )

    with st.chat_message(
        role,
        avatar=AVATARS[role]
    ):

        st.markdown(msg.content)


# --------------------------------------------------
# QUICK START QUESTIONS
# --------------------------------------------------

clicked = None

if not st.session_state.history:

    st.markdown("### Try asking:")

    cols = st.columns(2)

    starters = [
        "What are common COVID-19 symptoms?",
        "When should I see a doctor?",
        "How can I protect my elderly parents?",
        "How does handwashing help?"
    ]

    for i, q in enumerate(starters):

        if cols[i % 2].button(
            q,
            key=f"starter_{i}",
            use_container_width=True
        ):

            clicked = q


# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

question = st.chat_input(
    "Type your question..."
) or clicked


# --------------------------------------------------
# GENERATE ANSWER
# --------------------------------------------------

if question:

    with st.chat_message(
        "user",
        avatar=AVATARS["user"]
    ):

        st.markdown(question)

    chain = build_chain(
        api_key,
        model,
        temperature
    )

    # Keep only the selected number of previous turns
    recent = st.session_state.history[
        -2 * memory_turns:
    ]

    with st.chat_message(
        "assistant",
        avatar=AVATARS["assistant"]
    ):

        try:

            answer = st.write_stream(
                chain.stream(
                    {
                        "history": recent,
                        "question": question,
                        "audience": audience.lower()
                    }
                )
            )

        except Exception as e:

            st.error(f"Something went wrong: {e}")
            st.stop()

    # Save conversation history
    st.session_state.history.extend(
        [
            HumanMessage(content=question),
            AIMessage(content=answer)
        ]
    )

    # Refresh after quick-start selection
    if clicked:
        st.rerun()
