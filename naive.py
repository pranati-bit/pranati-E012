import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    r2_score,
)
from sklearn.preprocessing import LabelEncoder

# -----------------------------------
# Page Config
# -----------------------------------
st.set_page_config(page_title="DataScience Studio", layout="wide")

st.title("🚀 DataScience Studio: Auto-ML & Analytics")
st.markdown("Upload your dataset to explore patterns and deploy machine learning models instantly.")

# -----------------------------------
# File Upload (ONLY ONCE)
# -----------------------------------
uploaded_file = st.file_uploader("Upload your CSV dataset", type=["csv"])

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    # Create Tabs
    tab_eda, tab_ml = st.tabs(["📊 Exploratory Analysis", "🤖 ML Model Development"])

    # =====================================================
    # TAB 1: EDA
    # =====================================================
    with tab_eda:

        st.subheader("📈 General Dataset Analytics")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Rows", df.shape[0])
        col2.metric("Total Columns", df.shape[1])
        col3.metric("Missing Values", df.isnull().sum().sum())
        col4.metric("Duplicate Rows", df.duplicated().sum())

        st.divider()

        num_cols = df.select_dtypes(include=[np.number]).columns

        viz1, viz2 = st.columns(2)

        with viz1:
            st.write("#### Distribution Plot")
            if len(num_cols) > 0:
                selected_col = st.selectbox("Select column", num_cols)
                fig, ax = plt.subplots()
                sns.histplot(df[selected_col], kde=True, ax=ax)
                st.pyplot(fig)
            else:
                st.info("No numerical columns found.")

        with viz2:
            st.write("#### Correlation Heatmap")
            if len(num_cols) > 1:
                fig, ax = plt.subplots()
                sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm", ax=ax)
                st.pyplot(fig)
            else:
                st.info("Need at least two numeric columns.")

        st.write("#### Dataset Preview")
        st.dataframe(df.head(), use_container_width=True)

    # =====================================================
    # TAB 2: ML
    # =====================================================
    with tab_ml:

        col_settings, col_results = st.columns([1, 2])

        with col_settings:

            st.subheader("⚙️ Model Settings")

            task_type = st.radio("Select Task Type", ["Classification", "Regression"])

            columns = df.columns.tolist()

            target = st.selectbox("Select Target Column", columns)

            features = st.multiselect(
                "Select Feature Columns",
                [col for col in columns if col != target]
            )

            test_size = st.slider("Test Size (%)", 10, 50, 20) / 100

            if task_type == "Classification":
                model_type = st.selectbox(
                    "Select Naive Bayes Model",
                    ["GaussianNB", "MultinomialNB", "BernoulliNB"]
                )

            run_btn = st.button("🚀 Train Model")

        # ===========================
        # RESULTS
        # ===========================
        with col_results:

            st.subheader("🎯 Training Results")

            if run_btn:

                if len(features) == 0:
                    st.error("Please select at least one feature.")
                else:
                    try:
                        X = df[features]
                        y = df[target]

                        X = pd.get_dummies(X)

                        if task_type == "Classification":

                            if y.dtype == "object":
                                le = LabelEncoder()
                                y = le.fit_transform(y)

                            X_train, X_test, y_train, y_test = train_test_split(
                                X, y, test_size=test_size, random_state=42
                            )

                            if model_type == "GaussianNB":
                                model = GaussianNB()
                            elif model_type == "MultinomialNB":
                                model = MultinomialNB()
                            else:
                                model = BernoulliNB()

                            model.fit(X_train, y_train)
                            y_pred = model.predict(X_test)

                            acc = accuracy_score(y_test, y_pred)
                            st.success(f"Accuracy: {round(acc, 4)}")

                            st.text("Classification Report")
                            st.text(classification_report(y_test, y_pred))

                            st.subheader("Confusion Matrix")
                            cm = confusion_matrix(y_test, y_pred)

                            fig, ax = plt.subplots()
                            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
                            ax.set_xlabel("Predicted")
                            ax.set_ylabel("Actual")
                            st.pyplot(fig)

                        else:
                            # Regression
                            X_train, X_test, y_train, y_test = train_test_split(
                                X, y, test_size=test_size, random_state=42
                            )

                            model = LinearRegression()
                            model.fit(X_train, y_train)

                            y_pred = model.predict(X_test)

                            r2 = r2_score(y_test, y_pred)
                            st.success(f"R² Score: {round(r2, 4)}")

                            fig, ax = plt.subplots()
                            ax.scatter(y_test, y_pred)
                            ax.set_xlabel("Actual")
                            ax.set_ylabel("Predicted")
                            st.pyplot(fig)

                    except Exception as e:
                        st.error(f"Error: {e}")

else:
    st.info("Please upload a CSV file to begin.")