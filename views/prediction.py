import streamlit as st

from common import MODEL_COL, MODELS, load_test_users, meta, style

style()
st.title("Prediction")
info = meta()
users = load_test_users()
st.caption(f"We hid February from the models, asked them to predict it, then checked against what really happened: "
           f"{info['n_test']:,} active customers, {info['n_buyers']:,} of whom bought.")

model = st.selectbox("Model", MODELS)
col, thr = MODEL_COL[model], info["thresholds"][model]
pred = users[col] >= thr
real = users["label"] == 1
tp, fn = int((pred & real).sum()), int((~pred & real).sum())
fp, tn = int((pred & ~real).sum()), int((~pred & ~real).sum())
buyers, non = tp + fn, fp + tn
flagged = tp + fp


def box(title, n, sub, good):
    bg, border, dark = ("#E9F5EC", "#BFE0C7", "#1E5E2E") if good else ("#FDF0E6", "#F2CFB3", "#8A3B0B")
    return (f'<div class="box" style="background:{bg};border:1px solid {border};color:{dark}">'
            f'<p class="t">{title}</p><p class="n">{n:,}</p><p class="s">{sub}</p></div>')


a, b = st.columns(2)
a.markdown(box("Buyers correctly spotted", tp, f"{tp / max(buyers, 1) * 100:.0f}% of the {buyers:,} real buyers", True),
           unsafe_allow_html=True)
b.markdown(box("Buyers missed", fn, "They bought, but the model said they wouldn't", False), unsafe_allow_html=True)
st.write("")
c, d = st.columns(2)
c.markdown(box("False alarms", fp, "Flagged as buyers, but didn't buy", False), unsafe_allow_html=True)
d.markdown(box("Non-buyers correctly spotted", tn, f"{tn / max(non, 1) * 100:.0f}% of the {non:,} who didn't buy", True),
           unsafe_allow_html=True)

st.write("")
with st.container(border=True):
    st.subheader("In plain words")
    prec = tp / max(flagged, 1)
    st.markdown(
        f"- {model} flagged **{flagged:,}** customers as likely buyers. **{prec * 100:.0f}% of them really bought** "
        f"(about 1 in {max(1, round(1 / prec)) if prec else '–'}), compared with {info['base_rate'] * 100:.1f}% "
        f"(about 1 in {round(1 / info['base_rate'])}) if you guessed.\n"
        f"- It found **{tp / max(buyers, 1) * 100:.0f}% of next month's buyers** while flagging only "
        f"{flagged / len(users) * 100:.1f}% of customers.\n"
        f"- The cut-off ({thr * 100:.1f}%) was chosen on separate validation data to balance catching buyers "
        f"against false alarms.")
