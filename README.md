# Sales Funnel Drop-off Analysis & Prediction: Streamlit app

Final-year project app (BSc Computer Science, UWL). It shows where customers drop off in an e-commerce sales funnel and predicts which active customers will buy next month, using four trained models (LightGBM, EBM, Random Forest, Logistic Regression).

Data: REES46 "eCommerce Events History in Cosmetics Shop" (Kaggle), Oct 2019 – Feb 2020. Models were trained in Google Colab; this app loads the saved models and summary tables from `app_data/`.

## Pages
1. Overview: monthly KPIs, funnel, key findings
2. Funnel insights: month-by-month conversion and cart abandonment by segment
3. Customer targeting: ranked contact list (LightGBM or EBM), CSV export, email campaign preview (simulation)
4. Individual prediction detail: one customer's chance of buying and the reasons behind it
5. Prediction: correct and incorrect predictions on the February test month
6. Model comparison: all four models side by side

## Run locally
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```
