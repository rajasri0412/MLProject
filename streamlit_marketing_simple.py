"""Minimal Streamlit UI for marketing clustering (same idea as numerical_categorical.ipynb)."""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.title("Marketing data — K-Means")

csv_path = st.text_input("CSV path", "marketing_campaign.csv")
k = st.number_input("Number of clusters", min_value=2, max_value=15, value=3)

if st.button("Run clustering"):
    df = pd.read_csv(csv_path, sep="\t")
    df["Income"] = df["Income"].fillna(df["Income"].median())
    df.drop_duplicates(inplace=True)
    df.drop(["Z_CostContact", "Z_Revenue"], axis=1, inplace=True, errors="ignore")
    df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
    ref = pd.Timestamp("2024-12-31")
    df["Customer_Days"] = (ref - df["Dt_Customer"]).dt.days
    df["Age"] = 2024 - df["Year_Birth"]
    df.drop(["Year_Birth"], axis=1, inplace=True)
    df["Total_Spending"] = (
        df["MntWines"] + df["MntFruits"] + df["MntMeatProducts"]
        + df["MntFishProducts"] + df["MntSweetProducts"] + df["MntGoldProds"]
    )
    df.drop(
        ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"],
        axis=1, inplace=True,
    )
    df.drop(["ID", "Dt_Customer"], axis=1, inplace=True, errors="ignore")

    def cap_outliers(col):
        q1, q3 = col.quantile(0.25), col.quantile(0.75)
        iqr = q3 - q1
        return col.clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    df["Income"] = cap_outliers(df["Income"])
    df["Total_Spending"] = cap_outliers(df["Total_Spending"])
    df = pd.get_dummies(df, drop_first=True)

    X = df.drop(columns=["Response"]).astype(np.float64)
    scaled = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=int(k), random_state=42, n_init=10)
    df["Cluster"] = km.fit_predict(scaled)

    st.write(f"Rows: {len(df)}")
    st.bar_chart(df["Cluster"].value_counts().sort_index())
    st.dataframe(df[["Cluster", "Response"]].head(20) if "Response" in df.columns else df.head(20))
