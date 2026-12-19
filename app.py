import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer, build_store


@st.cache_resource
def load_store():
    cfg = json.load(open("outputs/rag_choice.json"))
    return cfg, build_store(cfg["strategy"])


cfg, store = load_store()

st.title("Airtel Care Desk")
if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        st.warning("Blocked: " + decision)
        outcome = "Blocked: " + decision
    else:
        reply = answer(question, store, cfg["k"], cfg["threshold"])
        if reply in (FALLBACK, REFUSAL):
            st.error(reply)
        else:
            st.success(reply)
        outcome = reply
    st.session_state.history.append((question, outcome))

st.sidebar.markdown("**History**")
for q, o in reversed(st.session_state.history):
    st.sidebar.markdown("**Q:** %s\n\n%s" % (q, o))
    st.sidebar.divider()