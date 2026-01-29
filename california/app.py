import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    r2_score,
    mean_squared_error
)

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Decision Tree ML App",
    layout="wide"
)

# ===============================
# LOAD CSS
# ===============================
def load_css():
    with open("style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# ===============================
# TITLE
# ===============================
st.title("🌳 Decision Tree – Classification & Regression")

# ===============================
# SIDEBAR
# ===============================
st.sidebar.header("Model Settings")

task_type = st.sidebar.selectbox(
    "Select Task Type",
    ["Regression", "Classification"]
)

max_depth = st.sidebar.slider("Max Depth", 1, 20, 5)
criterion = st.sidebar.selectbox(
    "Criterion",
    ["squared_error", "friedman_mse", "absolute_error"]
    if task_type == "Regression"
    else ["gini", "entropy", "log_loss"]
)

# ===============================
# LOAD DATA
# ===============================
st.header("Step 1: Load Dataset")

data_path = "data/housing.csv"

if not os.path.exists(data_path):
    st.error("housing.csv not found in data folder")
    st.stop()

df = pd.read_csv(data_path)
st.success("Dataset Loaded Successfully")

st.dataframe(df.head())

# ===============================
# DATA CLEANING
# ===============================
st.header("Step 2: Data Cleaning")

df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].mean())
st.success("Missing values handled")

# ===============================
# FEATURE & TARGET
# ===============================
X = df.drop("ocean_proximity", axis=1)
y = df["ocean_proximity"]

le = LabelEncoder()
y_encoded = le.fit_transform(y)

# ===============================
# TRAIN TEST SPLIT
# ===============================
if task_type == "Regression":
    y_model = y_encoded
else:
    y_model = y

X_train, X_test, y_train, y_test = train_test_split(
    X, y_model, test_size=0.2, random_state=42
)

# ===============================
# MODEL TRAINING
# ===============================
st.header("Step 3: Train Decision Tree")

if task_type == "Regression":
    model = DecisionTreeRegressor(
        max_depth=max_depth,
        criterion=criterion,
        random_state=42
    )
else:
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        criterion=criterion,
        random_state=42
    )

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ===============================
# RESULTS
# ===============================
st.header("Step 4: Results")

if task_type == "Regression":
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    col1, col2 = st.columns(2)
    col1.metric("R² Score", f"{r2:.3f}")
    col2.metric("RMSE", f"{rmse:.3f}")

else:
    cm = confusion_matrix(y_test, y_pred)

    col1, col2 = st.columns([1, 1])

    with col1:
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, cmap="Greens", ax=ax)
        st.pyplot(fig)

    with col2:
        st.text("Classification Report")
        st.text(classification_report(y_test, y_pred))
