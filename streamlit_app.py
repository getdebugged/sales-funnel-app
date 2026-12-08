import streamlit as st

st.set_page_config(page_title="Sales Funnel App", page_icon="📊", layout="wide")

pages = [
    st.Page("views/overview.py", title="Overview", default=True),
    st.Page("views/funnel.py", title="Funnel insights"),
    st.Page("views/targeting.py", title="Customer targeting"),
    st.Page("views/detail.py", title="Individual prediction detail"),
    st.Page("views/prediction.py", title="Prediction"),
    st.Page("views/models.py", title="Model comparison"),
]
with st.sidebar:
    st.markdown("### Sales Funnel App")
    st.caption("Drop-off analysis and purchase prediction · cosmetics online store, Oct 2019 – Feb 2020")
nav = st.navigation(pages)
nav.run()
