"""SMS ham/spam UI — train and save the model in text.ipynb first."""
from pathlib import Path

import joblib
import streamlit as st

# Model file must live next to this script (not “current folder” where you ran streamlit).
BASE = Path(__file__).resolve().parent

st.title("SMS: ham or spam?")
st.caption("Model file: text_spam_model.joblib next to this script.")

candidates = [
    BASE / "text_spam_model.joblib",
    Path.cwd() / "text_spam_model.joblib",
]
path = next((p for p in candidates if p.is_file()), None)

if path is None:
    st.error("Could not find `text_spam_model.joblib`.")
    st.markdown(
        "1. Open **text.ipynb** and run every cell through **Save the trained model** (joblib).\n"
        "2. Check that `text_spam_model.joblib` appears in your **ML_project** folder (same place as this `.py` file)."
    )
    st.caption(f"Searched: `{BASE}` and `{Path.cwd()}`")
    st.stop()

model = joblib.load(path)
msg = st.text_area("Message", "Hey are we still meeting at 6?")
if st.button("Predict"):
    pred = model.predict([msg.strip()])[0] if msg.strip() else "?"
    st.write("Prediction:", pred)
