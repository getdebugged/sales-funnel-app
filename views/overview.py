import plotly.graph_objects as go
import streamlit as st

from common import BLUE, GREEN, RED, load_csv, month_label, style

style()
kpi = load_csv("monthly_kpis.csv", index_col="month")
models = load_csv("final_model_comparison.csv", index_col="model")

top, right = st.columns([3, 1])
with top:
    st.title("Overview")
    st.caption("Cosmetics online store · Oct 2019 – Feb 2020")
with right:
    month = st.selectbox("Month", list(kpi.index), format_func=month_label)
k = kpi.loc[month]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Visits", f"{k['visits']:,.0f}")
c2.metric("Visit to purchase", f"{k['conversion_%']:.1f}%")
c3.metric("Cart abandonment", f"{k['cart_abandonment_%']:.0f}%")
c4.metric("Revenue", f"{k['revenue']:,.0f}")

with st.container(border=True):
    st.subheader("Where customers drop off")
    stages = ["Visit", "View product", "Add to cart", "Purchase"]
    vals = [k["visits"], k["views"], k["carts"], k["purchases"]]
    texts = [f"{vals[0]:,.0f}"] + [
        f"{v:,.0f}  (−{100 - v / p * 100:.0f}% from previous)" for v, p in zip(vals[1:], vals[:-1])]
    fig = go.Figure(go.Funnel(y=stages, x=vals, text=texts, textinfo="text", marker_color=BLUE,
                              connector={"line": {"color": "#E4E3DF"}}))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), font=dict(size=14))
    st.plotly_chart(fig, width="stretch")

st.subheader("Key findings")
lift5 = models.loc["LightGBM", "lift@5%"] if "LightGBM" in models.index else models["lift@5%"].max()
cards = [
    (f"{k['cart_abandonment_%']:.0f}%", "of carts are never paid for", RED),
    ("13 days", "away, and customers usually drift off", BLUE),
    ("2 weeks", "is when a cart reminder works best", BLUE),
    ("20+", "different products explored by the strongest buyers", BLUE),
    (f"{lift5:.0f}×", "better targeting than picking customers at random", GREEN),
]
cols = st.columns(5)
for col, (big, small, colour) in zip(cols, cards):
    col.markdown(f'<div class="card" style="border-top:4px solid {colour}; border-radius:0">'
                 f'<p class="big" style="color:{colour}">{big}</p><p class="small">{small}</p></div>',
                 unsafe_allow_html=True)
st.caption("The 13 days, 2 weeks and 20+ findings come from the EBM model's explanations. "
           "The targeting figure is LightGBM's result for the top 5% of active customers.")
