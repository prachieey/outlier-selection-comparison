import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.svm import SVC
from scipy import stats

st.set_page_config(page_title="Outlier Selection & Result Comparison", layout="wide")

st.title("Outlier Selection and Comparing Results")
st.write("""
This project detects outliers using different outlier selection techniques and compares machine learning model performance
before and after removing outliers.
""")

@st.cache_data
def load_data():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target
    return df

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV Dataset",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    df = load_data()
    
st.sidebar.header("Project Controls")
method = st.sidebar.selectbox(
    "Select Outlier Detection Method",
    ["Z-Score", "IQR", "Isolation Forest", "Local Outlier Factor"]
)

model_name = st.sidebar.selectbox(
    "Select ML Model",
    ["Random Forest", "KNN", "SVM"]
)

threshold = st.sidebar.slider("Sensitivity / Threshold", 1.5, 4.0, 3.0, 0.1)

st.subheader("Dataset Preview")
st.dataframe(df.head())

st.write("Dataset Shape:", df.shape)

X = df.drop("target", axis=1)
y = df["target"]

def remove_outliers_zscore(X, y, threshold=3.0):
    z_scores = np.abs(stats.zscore(X))
    mask = (z_scores < threshold).all(axis=1)
    return X[mask], y[mask], mask

def remove_outliers_iqr(X, y, multiplier=1.5):
    Q1 = X.quantile(0.25)
    Q3 = X.quantile(0.75)
    IQR = Q3 - Q1
    mask = ~((X < (Q1 - multiplier * IQR)) | (X > (Q3 + multiplier * IQR))).any(axis=1)
    return X[mask], y[mask], mask

def remove_outliers_isolation(X, y):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    iso = IsolationForest(contamination=0.08, random_state=42)
    preds = iso.fit_predict(X_scaled)
    mask = preds == 1
    return X[mask], y[mask], mask

def remove_outliers_lof(X, y):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    lof = LocalOutlierFactor(n_neighbors=20, contamination=0.08)
    preds = lof.fit_predict(X_scaled)
    mask = preds == 1
    return X[mask], y[mask], mask

def get_model(name):
    if name == "Random Forest":
        return RandomForestClassifier(random_state=42)
    elif name == "KNN":
        return KNeighborsClassifier(n_neighbors=5)
    else:
        return SVC(kernel="rbf", random_state=42)

def evaluate_model(X, y, model_name):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.25, random_state=42, stratify=y
    )
    model = get_model(model_name)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred)
    }

before_results = evaluate_model(X, y, model_name)

if method == "Z-Score":
    X_clean, y_clean, mask = remove_outliers_zscore(X, y, threshold)
elif method == "IQR":
    X_clean, y_clean, mask = remove_outliers_iqr(X, y, threshold)
elif method == "Isolation Forest":
    X_clean, y_clean, mask = remove_outliers_isolation(X, y)
else:
    X_clean, y_clean, mask = remove_outliers_lof(X, y)

after_results = evaluate_model(X_clean, y_clean, model_name)

col1, col2, col3 = st.columns(3)
col1.metric("Original Rows", len(df))
col2.metric("Cleaned Rows", len(X_clean))
col3.metric("Outliers Removed", len(df) - len(X_clean))

st.subheader("Performance Comparison")

comparison_df = pd.DataFrame({
    "Before Removing Outliers": before_results,
    "After Removing Outliers": after_results
}).T

st.dataframe(comparison_df)

fig, ax = plt.subplots()
comparison_df.plot(kind="bar", ax=ax)
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
ax.set_title(f"{model_name} Performance Before vs After Outlier Removal")
st.pyplot(fig)

st.subheader("Outlier Visualization")
feature_x = st.selectbox("Select X-axis Feature", X.columns, index=0)
feature_y = st.selectbox("Select Y-axis Feature", X.columns, index=1)

plot_df = df.copy()
plot_df["Outlier"] = np.where(mask, "Normal", "Outlier")

fig2, ax2 = plt.subplots()
for label in plot_df["Outlier"].unique():
    temp = plot_df[plot_df["Outlier"] == label]
    ax2.scatter(temp[feature_x], temp[feature_y], label=label, alpha=0.7)
ax2.set_xlabel(feature_x)
ax2.set_ylabel(feature_y)
ax2.set_title("Outlier Selection Visualization")
ax2.legend()
st.pyplot(fig2)

st.subheader("Conclusion")
st.write(f"""
Using **{method}**, the project removed **{len(df) - len(X_clean)}** outliers from the dataset.
The selected model was **{model_name}**. The comparison table shows how removing outliers affects accuracy,
precision, recall, and F1 score. This helps us understand whether outlier removal improves model performance.
""")
