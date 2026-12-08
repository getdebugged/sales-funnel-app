import numpy as np
import plotly.graph_objects as go
import streamlit as st

from common import (GREEN, LABELS, MODEL_COL, MODELS, RED, explain, fmt_value, load_csv,
                    load_test_users, meta, style)

style()
st.title("Individual prediction detail")
st.caption("Pick a customer and a model: see their chance of buying next month, and why.")

users = load_test_users()
info = meta()
typical = load_csv("typical_values.csv", index_col="feature")
rng = np.random.default_rng()

if "customer" not in st.session_state:
    st.session_state["customer"] = int(users[MODEL_COL["EBM"]].idxmax())

with st.container(border=True):
    a, b = st.columns(2)
    default_model = st.session_state.get("detail_model", "EBM")
    model = a.selectbox("Model", MODELS, index=MODELS.index(default_model))
    st.session_state["detail_model"] = model
    col = MODEL_COL[model]
    thr = info["thresholds"][model]
    typed = b.text_input("Customer ID", value=str(st.session_state["customer"]))
    q1, q2, q3 = st.columns(3)
    if q1.button("Top-ranked customer", width="stretch"):
        st.session_state["customer"] = int(users[col].idxmax()); st.rerun()
    if q2.button("Borderline customer", width="stretch"):
        near = (users[col] - thr).abs().nsmallest(30).index
        st.session_state["customer"] = int(rng.choice(near)); st.rerun()
    if q3.button("Random customer", width="stretch"):
        st.session_state["customer"] = int(rng.choice(users.index)); st.rerun()

try:
    cid = int(typed.strip())
except ValueError:
    cid = None
if cid is None or cid not in users.index:
    st.error("That customer ID isn't in the test set. Try one of the buttons above.")
    st.stop()
st.session_state["customer"] = cid
row = users.loc[cid]
p = float(row[col])

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(f'<div class="card"><p class="small">Chance of buying (calibrated)</p>'
                f'<p class="big" style="color:#1D5FB8">{"over 95%" if p > 0.95 else f"{p * 100:.1f}%"}</p>'
                f'<p class="small" style="color:#6B6A66">Average active customer: {info["base_rate"] * 100:.1f}%</p></div>',
                unsafe_allow_html=True)
with c2:
    buy = p >= thr
    badge = ('<span class="badge" style="background:#E3F2E6;color:#1E5E2E">Likely to buy</span>' if buy else
             '<span class="badge" style="background:#FDECEA;color:#8C1D18">Likely to drop off</span>')
    st.markdown(f'<div class="card"><p class="small">Model\'s decision</p><p style="margin:10px 0">{badge}</p>'
                f'<p class="small" style="color:#6B6A66">{model} cut-off: {thr * 100:.1f}%</p></div>',
                unsafe_allow_html=True)
with c3:
    real = int(row["label"]) == 1
    st.markdown(f'<div class="card"><p class="small">What really happened (Feb)</p>'
                f'<p class="big" style="color:{"#1E7B34" if real else "#8C1D18"}">{"Bought" if real else "Did not buy"}</p></div>',
                unsafe_allow_html=True)

with st.container(border=True):
    st.subheader("Why this score")
    contrib, method = explain(model, row)
    if contrib is None:
        st.info(method)
    else:
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)[::-1]
        names, hover = [], []
        for t in top.index:
            if t in LABELS:
                v = fmt_value(t, row[t])
                names.append(f"{LABELS[t]}: {v}")
                hover.append(f"This customer: {v}<br>Typical active customer: {fmt_value(t, typical.loc[t, 'all_active'])}"
                             f"<br>Typical buyer: {fmt_value(t, typical.loc[t, 'buyers'])}")
            else:
                names.append(t); hover.append("Two features working together")
        fig = go.Figure(go.Bar(x=top.values, y=names, orientation="h",
                               marker_color=[GREEN if v > 0 else RED for v in top.values],
                               customdata=hover, hovertemplate="%{customdata}<extra></extra>"))
        fig.add_vline(x=0, line_color="#888")
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=40), font=dict(size=14),
                          xaxis_title="← pushes towards dropping off   |   pushes towards buying →")
        st.plotly_chart(fig, width="stretch")
        st.caption(f"{method} Hover over a bar to compare this customer with a typical customer and a typical buyer.")

with st.container(border=True):
    st.subheader("All 4 models on this customer")
    cols = st.columns(4)
    for c, m in zip(cols, MODELS):
        pm = float(row[MODEL_COL[m]])
        verdict = "buy" if pm >= info["thresholds"][m] else "drop off"
        c.metric(m, "over 95%" if pm > 0.95 else f"{pm * 100:.1f}%", verdict,
                 delta_color="normal" if verdict == "buy" else "inverse")
