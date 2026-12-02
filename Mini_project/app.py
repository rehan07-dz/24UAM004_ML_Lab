import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# Page Configuration
st.set_page_config(page_title="Sleep Disorder ML Predictor", layout="wide")
st.title("😴 Sleep Disorder & Lifestyle Health Predictor")
st.markdown("**Mapped to ML Lab Syllabus:** Exp 01 (Preprocessing) • Exp 04 (Decision Tree) • Exp 06 (KNN) • Exp 08 (K-Means)")

# 1. Load & Preprocess Data (Exp 01)
@st.cache_data
def load_and_preprocess():
    df = pd.read_csv("sleep_data.csv")
    
    # Feature Selection: Drop ID and clinical metrics (Blood Pressure & Heart Rate)
    # so everyday users can check sleep risk without medical equipment
    df_clean = df.drop(columns=["Person ID", "Blood Pressure", "Heart Rate"]).copy()
    
    # Fill NaN in Sleep Disorder with 'Healthy'
    df_clean["Sleep Disorder"] = df_clean["Sleep Disorder"].fillna("Healthy")
    
    # Normalize BMI Category labels
    df_clean["BMI Category"] = df_clean["BMI Category"].replace({"Normal Weight": "Normal"})
    
    # Encode categorical columns
    le_gender = LabelEncoder()
    le_occ = LabelEncoder()
    le_bmi = LabelEncoder()
    le_target = LabelEncoder()
    
    df_clean["Gender"] = le_gender.fit_transform(df_clean["Gender"])
    df_clean["Occupation"] = le_occ.fit_transform(df_clean["Occupation"])
    df_clean["BMI Category"] = le_bmi.fit_transform(df_clean["BMI Category"])
    df_clean["Target"] = le_target.fit_transform(df_clean["Sleep Disorder"])
    
    feature_cols = [
        "Gender", "Age", "Occupation", "Sleep Duration", "Quality of Sleep",
        "Physical Activity Level", "Stress Level", "BMI Category", "Daily Steps"
    ]
    
    X = df_clean[feature_cols]
    y = df_clean["Target"]
    
    # Train-Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Standard Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_all_scaled = scaler.transform(X)
    
    return (
        df, df_clean, feature_cols, X_train, X_test, y_train, y_test,
        X_train_scaled, X_test_scaled, X_all_scaled, scaler,
        le_gender, le_occ, le_bmi, le_target
    )

(
    df_raw, df_clean, feature_cols, X_train, X_test, y_train, y_test,
    X_train_scaled, X_test_scaled, X_all_scaled, scaler,
    le_gender, le_occ, le_bmi, le_target
) = load_and_preprocess()

# Train Models
# Exp 08: K-Means Clustering (k=3)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df_clean["Cluster"] = kmeans.fit_predict(X_all_scaled)

# Exp 04: Decision Tree Classifier (max_depth=4 to capture Sleep, Stress & BMI rules)
dt_model = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
dt_model.fit(X_train_scaled, y_train)
dt_preds = dt_model.predict(X_test_scaled)
dt_acc = accuracy_score(y_test, dt_preds)

# Exp 06: KNN Classifier (k=5)
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)
knn_preds = knn_model.predict(X_test_scaled)
knn_acc = accuracy_score(y_test, knn_preds)

# Create 4 Tabs matching the workflow
tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Data Preprocessing (Exp 01)",
    "2️⃣ K-Means Clusters (Exp 08)",
    "3️⃣ Decision Tree & KNN (Exp 04 & 06)",
    "4️⃣ Live Sleep Health Predictor"
])

# --- TAB 1: PREPROCESSING ---
with tab1:
    st.subheader("Raw Dataset vs. Cleaned Lifestyle Features")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Raw Dataset (First 5 Rows)**")
        st.dataframe(df_raw.head())
    with col2:
        st.write("**Preprocessed Dataset (Clinical Columns Dropped + Encoded)**")
        st.dataframe(df_clean[feature_cols + ["Sleep Disorder"]].head())
    st.info(f"Total Records: {len(df_clean)} | Training Samples (80%): {len(X_train)} | Testing Samples (20%): {len(X_test)}")

# --- TAB 2: K-MEANS CLUSTERING ---
with tab2:
    st.subheader("Unsupervised Lifestyle Grouping (K-Means Clustering)")
    col1, col2 = st.columns(2)
    
    with col1:
        inertias = []
        K_range = range(1, 8)
        for k in K_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            km.fit(X_all_scaled)
            inertias.append(km.inertia_)
        
        fig_elbow, ax_elbow = plt.subplots(figsize=(6, 4))
        ax_elbow.plot(K_range, inertias, marker="o", color="#2b5c8f")
        ax_elbow.set_title("Elbow Method for Optimal k")
        ax_elbow.set_xlabel("Number of Clusters (k)")
        ax_elbow.set_ylabel("Inertia (WCSS)")
        ax_elbow.grid(True, linestyle="--", alpha=0.5)
        st.pyplot(fig_elbow)
        
    with col2:
        fig_clust, ax_clust = plt.subplots(figsize=(6, 4))
        sns.scatterplot(
            data=df_clean, x="Sleep Duration", y="Stress Level",
            hue="Cluster", palette="viridis", s=70, ax=ax_clust
        )
        ax_clust.set_title("Lifestyle Clusters: Sleep Duration vs. Stress Level")
        st.pyplot(fig_clust)

# --- TAB 3: SUPERVISED MODELS ---
with tab3:
    st.subheader("Model Comparison: Decision Tree vs. KNN")
    m1, m2 = st.columns(2)
    m1.metric("Decision Tree Accuracy (Exp 04)", f"{dt_acc * 100:.2f}%")
    m2.metric("KNN Accuracy, k=5 (Exp 06)", f"{knn_acc * 100:.2f}%")
    
    st.write("### Visual Decision Tree Structure (Pruned: max_depth=4)")
    fig_tree, ax_tree = plt.subplots(figsize=(18, 8))
    plot_tree(
        dt_model,
        feature_names=feature_cols,
        class_names=le_target.classes_,
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax_tree
    )
    st.pyplot(fig_tree)
    
    st.write("### Confusion Matrices")
    c1, c2 = st.columns(2)
    with c1:
        fig_cm1, ax_cm1 = plt.subplots(figsize=(5, 4))
        sns.heatmap(confusion_matrix(y_test, dt_preds), annot=True, fmt="d", cmap="Blues",
                    xticklabels=le_target.classes_, yticklabels=le_target.classes_, ax=ax_cm1)
        ax_cm1.set_title("Decision Tree Confusion Matrix")
        ax_cm1.set_xlabel("Predicted")
        ax_cm1.set_ylabel("Actual")
        st.pyplot(fig_cm1)
        
    with c2:
        fig_cm2, ax_cm2 = plt.subplots(figsize=(5, 4))
        sns.heatmap(confusion_matrix(y_test, knn_preds), annot=True, fmt="d", cmap="Greens",
                    xticklabels=le_target.classes_, yticklabels=le_target.classes_, ax=ax_cm2)
        ax_cm2.set_title("KNN (k=5) Confusion Matrix")
        ax_cm2.set_xlabel("Predicted")
        ax_cm2.set_ylabel("Actual")
        st.pyplot(fig_cm2)

# --- TAB 4: LIVE INTERACTIVE DEMO ---
with tab4:
    st.subheader("Test a Person's Daily Lifestyle Habits Live")
    col_a, col_b, col_c = st.columns(3)
    
    with col_a:
        gender = st.selectbox("Gender", le_gender.classes_)
        age = st.slider("Age", 20, 65, 35)
        occupation = st.selectbox("Occupation", le_occ.classes_)
        
    with col_b:
        bmi = st.selectbox("BMI Category", le_bmi.classes_)
        sleep_dur = st.slider("Sleep Duration (hours)", 4.0, 10.0, 7.0, 0.1)
        sleep_qual = st.slider("Quality of Sleep (1-10)", 1, 10, 7)
        
    with col_c:
        stress = st.slider("Stress Level (1-10)", 1, 10, 5)
        phys_act = st.slider("Physical Activity (mins/day)", 10, 100, 45)
        daily_steps = st.slider("Daily Steps", 2000, 12000, 6000, 500)
        
    if st.button("🔍 Predict Sleep Health", type="primary"):
        input_row = pd.DataFrame([[
            le_gender.transform([gender])[0],
            age,
            le_occ.transform([occupation])[0],
            sleep_dur,
            sleep_qual,
            phys_act,
            stress,
            le_bmi.transform([bmi])[0],
            daily_steps
        ]], columns=feature_cols)
        
        input_scaled = scaler.transform(input_row)
        dt_result = le_target.inverse_transform(dt_model.predict(input_scaled))[0]
        knn_result = le_target.inverse_transform(knn_model.predict(input_scaled))[0]
        cluster_id = kmeans.predict(input_scaled)[0]
        
        if dt_result == "Healthy":
            st.success(f"**Decision Tree:** {dt_result}  |  **KNN:** {knn_result}  |  **Lifestyle Cluster:** Group {cluster_id}")
        else:
            st.warning(f"**Decision Tree:** {dt_result}  |  **KNN:** {knn_result}  |  **Lifestyle Cluster:** Group {cluster_id}")