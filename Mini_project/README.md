# 😴 Sleep Disorder & Lifestyle Health Predictor

An interactive Machine Learning web application built with Python and Streamlit that predicts whether an individual is at risk of Insomnia, Sleep Apnea, or has a Healthy sleep profile based purely on everyday lifestyle habits—without requiring clinical blood pressure or heart rate equipment.

---

## 🎯 Project Overview
Many people experience sleep disorders linked to daily habits such as sleep duration, stress levels, physical activity, and BMI. This project applies a complete end-to-end Machine Learning pipeline to:
1. Cluster individuals into natural lifestyle groups using unsupervised learning.
2. Classify sleep disorder risk using interpretable supervised learning algorithms.
3. Provide a real-time interactive interface where users can adjust lifestyle sliders and view live predictions immediately.

---

## 📚 Machine Learning Lab Syllabus Mapping
This mini-project directly implements core concepts from the Machine Learning Lab (AY 2026-27):

| Lab Experiment | Concept Implemented | How It Is Used in This Project |
| :--- | :--- | :--- |
| Exp 01 | Data Preprocessing | Feature selection (removing clinical BP/HR columns for everyday usability), handling missing NaN values, LabelEncoder for categorical variables, StandardScaler normalization, and an 80/20 stratified train-test split. |
| Exp 04 | Decision Tree Classifier | Gini-impurity attribute selection with pruning (max_depth=4) to prevent overfitting, complete with a visual if-else tree diagram. |
| Exp 06 | K-Nearest Neighbors (KNN) | Distance-based similarity classification (k=5) evaluated alongside the Decision Tree using Accuracy and Confusion Matrices. |
| Exp 08 | K-Means Clustering | Unsupervised grouping of individuals into 3 lifestyle clusters (k=3), validated using the Elbow Method (WCSS). |

---

## 🛠️ Tech Stack
- Language: Python 3.x
- Web Framework: Streamlit
- Data Manipulation: Pandas, NumPy
- Machine Learning: Scikit-Learn
- Data Visualization: Matplotlib, Seaborn

---

## 📂 Repository Structure
```text
sleep-disorder-ml-predictor/
│
├── app.py               # Main Streamlit application & ML pipeline
├── sleep_data.csv       # Sleep Health and Lifestyle dataset (374 records)
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
