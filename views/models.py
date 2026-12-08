import plotly.graph_objects as go
import streamlit as st

from common import BLUE, load_csv, meta, style

style()
st.title("Model comparison")
info = meta()
st.caption(f"4 models, tested on {info['n_test']:,} active customers they never saw "
           f"({info['n_buyers']:,} bought in February).")

res = load_csv("final_model_comparison.csv", index_col="model")
order = res["pr_auc"].sort_values(ascending=False).index.tolist()

with st.container(border=True):
    st.subheader("How well each model finds buyers (PR-AUC, higher is better)")
    names = order + ["Random guessing"]
    vals = [res.loc[m, "pr_auc"] for m in order] + [info["base_rate"]]
    colours = [BLUE if m in ("EBM", "LightGBM") else "#A8A7A2" for m in order] + ["#E4E3DF"]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color=colours,
                           text=[f"{v:.3f}" for v in vals], textposition="outside"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, max(vals) * 1.2])
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), font=dict(size=14))
    st.plotly_chart(fig, width="stretch")

with st.container(border=True):
    st.subheader("All scores")
    kind = {"LightGBM": "Black box", "Random Forest": "Black box", "EBM": "Glass box", "Logistic Regression": "Glass box"}
    t = res.loc[order]
    table = {
        "Type": [kind.get(m, "") for m in order],
        "PR-AUC": t["pr_auc"].round(3), "ROC-AUC": t["roc_auc"].round(3),
        "Recall": (t["recall"] * 100).round(0).astype(int).astype(str) + "%",
        "Precision": (t["precision"] * 100).round(0).astype(int).astype(str) + "%",
        "Lift, top 1%": t["lift@1%"].round(1).astype(str) + "×",
        "Buyers reached, top 5%": (t["buyers_captured@5%"] * 100).round(0).astype(int).astype(str) + "%",
    }
    import pandas as pd
    st.dataframe(pd.DataFrame(table, index=order), width="stretch")

with st.container(border=True):
    st.subheader("Why EBM is the chosen model")
    lines = []
    if {"EBM", "LightGBM", "Logistic Regression"} <= set(res.index):
        e, l, lr = res.loc["EBM", "pr_auc"], res.loc["LightGBM", "pr_auc"], res.loc["Logistic Regression", "pr_auc"]
        lines.append(f"Practically as accurate as the best black box: {abs(l - e) / l * 100:.1f}% "
                     f"{'behind' if e < l else 'ahead of'} LightGBM on PR-AUC.")
        lines.append(f"{(e - lr) / lr * 100:.1f}% better than Logistic Regression, the other explainable model.")
    lines.append("Its explanations are exact: every prediction is the sum of the feature contributions "
                 "shown on the Individual prediction detail page.")
    try:
        sv = load_csv("shap_vs_ebm.csv", index_col=0)
        rho = sv["rank_SHAP"].corr(sv["rank_EBM"], method="spearman")
        t5 = len(set(sv.nsmallest(5, "rank_SHAP").index) & set(sv.nsmallest(5, "rank_EBM").index))
        t10 = len(set(sv.nsmallest(10, "rank_SHAP").index) & set(sv.nsmallest(10, "rank_EBM").index))
        lines.append(f"Cross-checked against LightGBM + SHAP: rank correlation {rho:.2f}, "
                     f"{t5} of the top 5 and {t10} of the top 10 features agree.")
    except FileNotFoundError:
        pass
    lines.append("LightGBM, the most accurate model, ranks customers on the Customer targeting page.")
    st.markdown("\n".join(f"- {x}" for x in lines))
