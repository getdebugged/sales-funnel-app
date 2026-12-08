import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import BLUE, GREY, RED, load_csv, month_label, style

style()
st.title("Funnel insights")
st.caption("Where are we losing customers, and which groups lose the most?")


def bars(labels, values, title, horizontal=False, height=260):
    worst = max(range(len(values)), key=lambda i: values[i])
    colours = [RED if i == worst else GREY for i in range(len(values))]
    text = [f"{v:.0f}%" for v in values]
    if horizontal:
        fig = go.Figure(go.Bar(y=labels, x=values, orientation="h", marker_color=colours, text=text,
                               textposition="outside"))
        fig.update_xaxes(range=[0, 100], title="Cart abandonment %")
        fig.update_yaxes(autorange="reversed")
    else:
        fig = go.Figure(go.Bar(x=labels, y=values, marker_color=colours, text=text, textposition="outside"))
        fig.update_yaxes(range=[0, 105], title="Cart abandonment %")
    fig.update_layout(title=dict(text=title, font=dict(size=15)), height=height,
                      margin=dict(l=10, r=10, t=50, b=10), showlegend=False)
    return fig


# ---------------- month by month ----------------
ms = load_csv("funnel_monthly_stages.csv")
wide = ms.pivot(index="month", columns="stage", values="sessions")
table = pd.DataFrame({
    "Visit → View": wide["View"] / wide["Visit"] * 100,
    "View → Cart": wide["Add to Cart"] / wide["View"] * 100,
    "Cart → Purchase": wide["Purchase"] / wide["Add to Cart"] * 100,
    "Visit → Purchase": wide["Purchase"] / wide["Visit"] * 100,
}).T
table.columns = [month_label(m) for m in table.columns]

with st.container(border=True):
    left, right = st.columns([3, 2])
    left.subheader("Month by month")
    pick = right.selectbox("Highlight month", list(table.columns))
    st.dataframe(
        table.style.format("{:.1f}%").apply(
            lambda col: ["background-color:#E8F0FB; font-weight:600" if col.name == pick else "" for _ in col]),
        width="stretch")
    conv = table.loc["Visit → Purchase"]
    best, worst = conv.idxmax(), conv.idxmin()
    st.markdown(f"**{best}** converted best ({conv[best]:.2f}% of visits ended in a purchase) and "
                f"**{worst}** worst ({conv[worst]:.2f}%). {pick}: {conv[pick]:.2f}%.")

# ---------------- segments ----------------
st.subheader("Which customers abandon their cart most?")
price = load_csv("funnel_by_price.csv")
visitor = load_csv("funnel_by_visitor.csv")
weekday = load_csv("funnel_by_weekday.csv")
hour = load_csv("funnel_by_hour.csv")
brand = load_csv("funnel_by_brand.csv")


def headline(df, col):
    i = df["cart_abandonment_%"].idxmax()
    return f"Worst: **{df.loc[i, col]}** at {df.loc[i, 'cart_abandonment_%']:.0f}%"


c1, c2, c3 = st.columns(3)
with c1:
    with st.container(border=True):
        st.plotly_chart(bars(price["price_band"].astype(str), price["cart_abandonment_%"], "By price band"),
                        width="stretch")
        st.markdown(headline(price, "price_band"))
with c2:
    with st.container(border=True):
        st.plotly_chart(bars(visitor["visitor_type"], visitor["cart_abandonment_%"], "New vs returning"),
                        width="stretch")
        st.markdown(headline(visitor, "visitor_type"))
with c3:
    with st.container(border=True):
        st.plotly_chart(bars([d[:3] for d in weekday["weekday"]], weekday["cart_abandonment_%"], "By day of week"),
                        width="stretch")
        st.markdown(headline(weekday, "weekday"))

c4, c5 = st.columns(2)
with c4:
    with st.container(border=True):
        fig = bars(hour["hour"].astype(str), hour["cart_abandonment_%"], "By hour of day (UTC)")
        st.plotly_chart(fig, width="stretch")
        best_h = hour.loc[hour["overall_conversion_%"].idxmax(), "hour"]
        st.markdown(f"Highest visit-to-purchase conversion at **{best_h}:00 UTC**: a good time for campaigns.")
with c5:
    with st.container(border=True):
        b = brand.sort_values("cart_abandonment_%", ascending=False)
        st.plotly_chart(bars(list(b["brand"]), list(b["cart_abandonment_%"]),
                             "By brand (top 15 brands by cart adds)", horizontal=True, height=420),
                        width="stretch")
        st.markdown(headline(brand, "brand"))
