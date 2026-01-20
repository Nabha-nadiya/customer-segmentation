# import necessary libraries
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from kneed import KneeLocator
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import LabelEncoder

# page setup
st.set_page_config(
    page_icon="👥",
    page_title="Customer Segmentation",
    layout="wide"
)

# ===== SIDEBAR LOGO & TITLE (ADDED AS REQUESTED) =====
with st.sidebar:
    st.image("logo.png", width=120)
    st.title("Customer Segmentation")

# load the data
file = st.file_uploader("Upload CSV file", type=["csv"])
df = None

if file:
    df = pd.read_csv(file)

    with st.sidebar:
        features = st.multiselect(
            "Select Features:",
            options=df.columns,
            default=["Annual Income (k$)", "Spending Score (1-100)"]
        )
        df = df.loc[:, features]


def preprocessing(df):
    encoder = LabelEncoder()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = encoder.fit_transform(df[col])


def elbow(df):
    out = []
    k_values = range(1, 11)

    for i in k_values:
        model = KMeans(n_clusters=i, random_state=42)
        model.fit(df)
        out.append(model.inertia_)

    KL = KneeLocator(
        k_values,
        out,
        curve="convex",
        direction="decreasing"
    )

    df1 = pd.DataFrame({
        "K_val": k_values,
        "inertia": out
    })

    st.subheader("Elbow Curve")
    st.line_chart(data=df1, x="K_val", y="inertia")

    return KL.elbow


if df is not None:
    st.subheader("Sample data")
    st.write(df.sample(10))

    preprocessing(df)

    # optimized K value
    K = elbow(df)

    # model training
    model = KMeans(n_clusters=K, random_state=42)
    model.fit(df)

    labels = model.labels_
    df["clusters"] = labels

    # visualization
    st.subheader("Clustered Data")
    st.scatter_chart(
        data=df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        color="clusters"
    )
