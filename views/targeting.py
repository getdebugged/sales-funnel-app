import streamlit as st

from common import MODEL_COL, load_test_users, meta, style

style()
st.title("Customer targeting")
st.caption("Who should marketing contact next month? Active customers ranked by their chance of buying.")

users = load_test_users()
info = meta()
base = info["base_rate"]

with st.container(border=True):
    a, b = st.columns([1, 2])
    model = a.selectbox("Ranking model", ["LightGBM", "EBM"],
                        help="LightGBM is the most accurate ranker. EBM is almost as accurate and fully explainable.")
    pct = b.slider("How many customers can you contact? (% of active customers)", 1, 20, 5, format="%d%%")

col = MODEL_COL[model]
ranked = users.sort_values(col, ascending=False)
k = max(1, int(len(ranked) * pct / 100))
top = ranked.head(k)
expected = float(top[col].sum())
random_pick = k * base
actual = int(top["label"].sum())
reached = actual / max(1, int(users["label"].sum())) * 100
lift = (actual / k) / base if base else 0

st.markdown(f"#### Top {pct}% · {k:,} customers")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Expected buyers in list", f"≈{expected:,.0f}", help="Sum of the model's calibrated chances")
m2.metric("If picked at random", f"≈{random_pick:,.0f}")
m3.metric("Better than random", f"{lift:.1f}×", help="Checked against what really happened in February")
m4.metric("Share of all buyers reached", f"{reached:.0f}%")

with st.container(border=True):
    h1, h2, h3 = st.columns([2, 1, 1])
    h1.subheader("Ranked contact list")
    out = top[[col, "recency_days", "label"]].copy()
    out.insert(0, "Rank", range(1, len(out) + 1))
    out = out.reset_index().rename(columns={"user_id": "Customer", col: "Chance of buying",
                                            "recency_days": "Days since last visit",
                                            "label": "Actually bought (test)"})
    out["Chance of buying"] = (out["Chance of buying"] * 100).round(1)
    out["Days since last visit"] = out["Days since last visit"].round(1)
    out["Actually bought (test)"] = out["Actually bought (test)"].map({1: "Yes", 0: "No"})
    h2.download_button("Download list (CSV)", out.to_csv(index=False).encode(),
                       file_name=f"contact_list_top{pct}pct_{model}.csv", mime="text/csv",
                       width="stretch")
    if h3.button("Prepare email campaign", type="primary", width="stretch"):
        st.session_state["show_campaign"] = True
    st.caption("Click a row to see why that customer is on the list.")
    shown = out.head(500)
    event = st.dataframe(shown, hide_index=True, width="stretch", height=360,
                         on_select="rerun", selection_mode="single-row",
                         column_config={"Chance of buying": st.column_config.ProgressColumn(
                             "Chance of buying", format="%.1f%%", min_value=0, max_value=100)})
    if len(out) > 500:
        st.caption(f"Showing the first 500 of {len(out):,}. The download contains the full list.")
    rows = event.selection.rows if event and hasattr(event, "selection") else []
    if rows:
        st.session_state["customer"] = int(shown.iloc[rows[0]]["Customer"])
        st.session_state["detail_model"] = model
        st.switch_page("views/detail.py")

if st.session_state.get("show_campaign"):
    with st.container(border=True):
        t1, t2 = st.columns([3, 1])
        t1.subheader("Email campaign preview")
        t2.markdown('<span class="badge" style="background:#FFF3D6;color:#6B4A00">Simulation: no emails are sent</span>',
                    unsafe_allow_html=True)
        e1, e2 = st.columns([3, 2])
        e1.info("**Subject:** Still thinking about it?\n\nHi there, the items in your basket are waiting for you. "
                "Complete your order this week and enjoy free delivery.")
        e2.markdown(f"**Recipients:** {k:,} customers  \n**Expected buyers:** ≈{expected:,.0f}  \n"
                    f"**Export for:** Mailchimp, HubSpot or an AI email agent (use the CSV download)")
        st.caption("The dataset is anonymised and has no email addresses, so the app prepares the campaign "
                   "but a real email tool would send it.")
