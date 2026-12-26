"""Web demo. Run locally with: streamlit run app.py"""
import streamlit as st

from agent import ask, df, get_verdict

MAX_QUESTIONS = 10  # per visitor session, protects the free API quota
LABELS = {"DIFFERENT": ("Real difference", "green"), "NOT_PROVEN": ("Not proven", "orange"),
          "CANNOT_ANSWER": ("The data cannot answer this", "gray")}

st.set_page_config(page_title="Careful Review Analyst")
st.title("Careful Review Analyst")
st.write("An AI agent that checks whether a rating gap is real before it recommends a product.")

names = sorted(df["product"].unique())
left, right = st.columns(2)
a = left.selectbox("Product A", names, index=0)
b = right.selectbox("Product B", names, index=1)
compare = st.button("Is one rated better?", type="primary", disabled=a == b)
typed = st.chat_input("Or ask your own question about the reviews", max_chars=300)
question = f'Are "{a}" and "{b}" rated differently?' if compare else typed

st.session_state.setdefault("history", [])
if question and len(st.session_state.history) >= MAX_QUESTIONS:
    st.info(f"This demo allows {MAX_QUESTIONS} questions per visit.")
elif question:
    with st.spinner("Checking the evidence..."):
        try:
            answer, trace = ask(question)
            st.session_state.history.insert(0, (question, answer, trace))
        except Exception:
            st.error("The language model is unavailable right now. Please try again in a minute.")

for question, answer, trace in st.session_state.history:
    with st.container(border=True):
        st.markdown(f"**{question}**")
        label = LABELS.get(get_verdict(answer))
        if label:
            st.markdown(f":{label[1]}[**{label[0]}**]")
        st.write(answer.split("VERDICT:")[0].rstrip("* \n"))
        with st.expander(f"What the agent did ({len(trace)} tool calls)"):
            st.json(trace)

st.caption("Each product shows 80 reviews sampled from [Sephora Products and Skincare Reviews]"
           "(https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews) by nadyinky, CC BY 4.0.")
