"""E4: offline care console. Usage: streamlit run app.py (local only; no key, no network)."""
import json
from pathlib import Path

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import Store, answer, load

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def setup():
    choice = json.loads((ROOT / "outputs" / "rag_choice.json").read_text(encoding="utf-8"))
    kb, _ = load()
    return Store(kb, choice["strategy"]), choice


st.title("Care desk assistant")
store, choice = setup()
if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = "Blocked: " + decision
        st.warning(outcome)
    else:
        outcome = answer(store, question, choice["k"], choice["threshold"])
        (st.error if outcome in (FALLBACK, REFUSAL) else st.success)(outcome)
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("**History**")
for item in st.session_state.history:
    st.sidebar.markdown("**Q:** %s  \n**A:** %s" % (item["question"], item["outcome"]))
    st.sidebar.divider()
