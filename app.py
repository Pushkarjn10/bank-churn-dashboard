from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# Configure page layout
st.set_page_config(page_title="European Bank Churn Insights", layout="wide", initial_sidebar_state="expanded")

# Load and process data with caching
@st.cache_data
def load_data():
    path = Path(__file__).parent / "European_Bank.csv"
    df = pd.read_csv(path)

    # Convert categorical variables and create robust derived segments
    def segment_age(age):
        if age < 30: return '<30'
        elif age <= 45: return '30–45'
        elif age <= 60: return '46–60'
        else: return '60+'
    df['AgeSegment'] = df['Age'].apply(segment_age)

    def segment_credit(score):
        if score < 580: return 'Low'
        elif score < 670: return 'Medium'
        else: return 'High'
    df['CreditScoreBand'] = df['CreditScore'].apply(segment_credit)

    def segment_tenure(tenure):
        if tenure <= 2: return 'New'
        elif tenure <= 7: return 'Mid-term'
        else: return 'Long-term'
    df['TenureGroup'] = df['Tenure'].apply(segment_tenure)

    non_zero = df[df['Balance'] > 0]['Balance']
    median_val = float(non_zero.median()) if not non_zero.empty else 100000.0
    def segment_balance(balance):
        if balance == 0: return 'Zero-balance'
        elif balance <= median_val: return 'Low-balance'
        else: return 'High-balance'
    df['BalanceSegment'] = df['Balance'].apply(segment_balance)

    # High-Value Customer identification
    df['HighValueCustomer'] = df['Balance'] >= df['Balance'].quantile(0.75)

    # Cast types strictly to prevent downstream mapping/Plotly failures
    df['Exited'] = df['Exited'].astype(int)
    df['NumOfProducts'] = df['NumOfProducts'].astype(int)
    df['IsActiveMember'] = df['IsActiveMember'].astype(int)
    df['Balance'] = df['Balance'].astype(float)
    df['EstimatedSalary'] = df['EstimatedSalary'].astype(float)

    df['Activity'] = df['IsActiveMember'].map({1: 'Active', 0: 'Inactive'})
    return df.drop(columns=['Surname'])

try:
    df = load_data()
except Exception as e:
    st.error(f"Failed to load dataset. Details: {e}")
    st.stop()

# --- Sidebar Filters ---
st.sidebar.title("Segment Filters")
mask = pd.Series(True, index=df.index)
for label, col in [("Geography", "Geography"), ("Gender", "Gender"), ("Age Segment", "AgeSegment"),
                   ("Tenure Group", "TenureGroup"), ("Credit Band", "CreditScoreBand"),
                   ("Balance Segment", "BalanceSegment"), ("Activity", "Activity")]:
    options = sorted(df[col].unique())
    mask &= df[col].isin(st.sidebar.multiselect(label, options, default=options))
data = df[mask]

st.title("Customer Churn & Segmentation Insights")
if data.empty:
    st.warning("No customers match the selected filters.")
    st.stop()

def pct(x):
    return "N/A" if pd.isna(x) else f"{x * 100:.2f}%"

def rate(d, keys):
    t = d.groupby(keys)["Exited"].agg(Customers="count", Churners="sum", ChurnRate="mean").reset_index()
    t["ChurnRate"] *= 100
    return t

def chart(d, col, title):
    fig = px.bar(rate(d, col), x=col, y="ChurnRate", title=title, text_auto=".1f",
                 hover_data=["Customers", "Churners"], labels={"ChurnRate": "Churn Rate (%)"},
                 category_orders={"AgeSegment": ["<30", "30–45", "46–60", "60+"],
                                  "TenureGroup": ["New", "Mid-term", "Long-term"]})
    st.plotly_chart(fig, use_container_width=True)

activity = data.groupby("IsActiveMember")["Exited"].mean()
drop = activity.get(0, np.nan) - activity.get(1, np.nan)
k = st.columns(5)
k[0].metric("Customers", f"{len(data):,}")
k[1].metric("Churn Rate", pct(data["Exited"].mean()))
k[2].metric("High-Value Churn Ratio", pct(data.loc[data["HighValueCustomer"], "Exited"].mean()))
k[3].metric("Engagement Drop", "N/A" if pd.isna(drop) else f"{drop * 100:.1f} pts",
            help="Inactive churn rate minus active churn rate")
k[4].metric("Balance Lost", f"€{data.loc[data['Exited'] == 1, 'Balance'].sum() / 1e6:,.1f}M")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overall Summary", "Geography", "Age & Tenure",
                                        "High-Value Explorer", "Drill-Down"])
with tab1:
    dim = st.selectbox("Segment", ["Gender", "AgeSegment", "Geography", "CreditScoreBand",
                                   "TenureGroup", "BalanceSegment", "Activity", "NumOfProducts"])
    chart(data, dim, f"Churn Rate by {dim}")
    t = rate(data, dim)
    t["Share of Customers %"] = t["Customers"] / len(data) * 100
    t["Share of Churn %"] = t["Churners"] / max(t["Churners"].sum(), 1) * 100
    st.dataframe(t.round(2), use_container_width=True, hide_index=True)
    st.subheader("Churned vs Retained Profile (averages)")
    profile = data.groupby("Exited")[["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
                                      "IsActiveMember", "EstimatedSalary"]].mean()
    st.dataframe(profile.rename(index={0: "Retained", 1: "Churned"}).T.round(2), use_container_width=True)

with tab2:
    chart(data, "Geography", "Churn Rate by Country")
    geo = rate(data, "Geography")
    overall = data["Exited"].mean() * 100
    geo["Geographic Risk Index"] = geo["ChurnRate"] / overall if overall else 0
    st.dataframe(geo.round(2), use_container_width=True, hide_index=True)
    st.caption("Risk Index = country churn rate / churn rate of the current selection.")
    heat = data.pivot_table(index="Geography", columns="AgeSegment", values="Exited") * 100
    st.plotly_chart(px.imshow(heat, text_auto=".1f", color_continuous_scale="reds",
                              title="Geography x Age Churn (%)"), use_container_width=True)

with tab3:
    left, right = st.columns(2)
    with left:
        chart(data, "AgeSegment", "Churn by Age")
    with right:
        chart(data, "TenureGroup", "Churn by Tenure")
    chart(data, "Activity", "Engagement vs Churn")

with tab4:
    hv = data[data["HighValueCustomer"]].copy()
    st.caption("High-value = top 25% of all customers by balance.")
    if hv.empty:
        st.info("No high-value customers in this selection.")
    else:
        a, b, c = st.columns(3)
        a.metric("High-Value Customers", f"{len(hv):,}")
        b.metric("Churners", f"{int(hv['Exited'].sum()):,}")
        c.metric("Balance Lost", f"€{hv.loc[hv['Exited'] == 1, 'Balance'].sum():,.0f}")
        hv["Status"] = hv["Exited"].map({0: "Retained", 1: "Churned"})
        st.plotly_chart(px.scatter(hv, x="EstimatedSalary", y="Balance", color="Status", opacity=0.6),
                        use_container_width=True)
    q = pd.qcut(df["EstimatedSalary"], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"]).loc[data.index]
    st.markdown("**Churn % by salary quartile and balance segment**")
    st.dataframe((pd.crosstab(q, data["BalanceSegment"], values=data["Exited"], aggfunc="mean") * 100).round(2),
                 use_container_width=True)

with tab5:
    a, b = st.columns(2)
    country = a.selectbox("Country", sorted(data["Geography"].unique()))
    sub = data[data["Geography"] == country]
    age = b.selectbox("Age Segment", sorted(sub["AgeSegment"].unique()))
    sub = sub[sub["AgeSegment"] == age]
    st.metric("Segment Churn Rate", pct(sub["Exited"].mean()))
    if st.checkbox("Show churned customers only", value=True):
        sub = sub[sub["Exited"] == 1]
    st.dataframe(sub[["CustomerId", "CreditScore", "Gender", "Age", "Tenure", "Balance",
                      "NumOfProducts", "Activity", "EstimatedSalary", "Exited"]],
                 use_container_width=True, hide_index=True)
