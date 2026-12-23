"""Feedback: a few short questions, kept in runs/demo/<pack>/feedback.jsonl for the team to read."""

from __future__ import annotations

import datetime as dt
import json

import pandas as pd
import streamlit as st

import common as c

c.page("Tell us what you think")
pack = c.demo_pack()

st.markdown("Short answers are fine, and you can skip any question. There are no wrong answers: if something was "
            "unclear, that helps us most. Please do not write anything confidential about your own projects.")

UNDERSTOOD = "I understood what the agents did (1 = not at all, 5 = fully)"
USE = "If this worked on your projects, what would you do with the draft?"
with st.form("feedback", clear_on_submit=True):
    role = st.selectbox("Your work", ["Estimator", "Designer", "Site or project management", "Software or research",
                                      "Other"], index=None, placeholder="Choose one")
    understood = st.slider(UNDERSTOOD, 1, 5, 3)
    unclear = st.text_area("Which step was unclear?", height=80)
    use = st.radio(USE, ["Check and correct it", "Use parts of it", "Redo the work anyway", "Not sure"], index=None)
    trust = st.text_area("What would you need to see to trust it?", height=80)
    wrong = st.text_area("What does your company do that this would get wrong?", height=80)
    other = st.text_area("Anything else?", height=80)
    sent = st.form_submit_button("Send", type="primary")
if sent:
    c.add_feedback(pack, {"at": dt.datetime.now().isoformat(timespec="seconds"), "role": role, "understood": understood,
                          "unclear": unclear, "use": use, "trust": trust, "wrong": wrong, "other": other})
    st.success("Thank you. Your answers are saved for the team.")

if c.full_app():
    st.divider()
    answers = c.read_feedback(pack)
    st.subheader(f"Answers so far ({len(answers)})")
    if answers:
        st.dataframe(pd.DataFrame(answers), hide_index=True, width="stretch")
