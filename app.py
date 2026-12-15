
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="CardioCluster | ECG Analysis",
    page_icon="❤️",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.main {
    background-color: #f5f8fc;
}
.title {
    font-size: 36px;
    font-weight: bold;
    color: #12345a;
}
.subtitle {
    color: #64748b;
    font-size: 16px;
}
div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.markdown(
    '<p class="title">❤️ CardioCluster</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Intelligent ECG Pattern Classification and Abnormality Detection Using Ensemble Machine Learning</p>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- SIDEBAR ----------------

st.sidebar.title("CardioCluster")
st.sidebar.info("ECG Analysis Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "ECG Dataset",
        "Model Training",
        "Prediction",
        "About Project"
    ]
)

# ---------------- SESSION STATE ----------------

if "model" not in st.session_state:
    st.session_state.model = None

if "scaler" not in st.session_state:
    st.session_state.scaler = None

if "encoder" not in st.session_state:
    st.session_state.encoder = None

if "features" not in st.session_state:
    st.session_state.features = None


# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.header("Dashboard Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Project", "CardioCluster")
    col2.metric("Technology", "Machine Learning")
    col3.metric("Classification", "ECG Patterns")

    st.subheader("Project Objective")

    st.write("""
    CardioCluster is an intelligent ECG analysis prototype
    designed to classify ECG patterns using ensemble
    machine learning algorithms.

    The system combines multiple machine learning models
    to analyse ECG feature datasets and generate
    classification predictions.
    """)

    st.subheader("System Workflow")

    st.write("""
    1. Upload ECG feature dataset.
    2. Preprocess the dataset.
    3. Extract and select ECG features.
    4. Train machine learning algorithms.
    5. Combine predictions using ensemble learning.
    6. Display classification results.
    """)

    st.warning(
        "This is an educational research prototype, "
        "not a medical diagnostic system."
    )


# ---------------- DATASET ----------------

elif page == "ECG Dataset":

    st.header("Upload ECG Dataset")

    uploaded_file = st.file_uploader(
        "Upload ECG CSV Dataset",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            st.success("Dataset uploaded successfully!")

            st.subheader("Dataset Preview")
            st.dataframe(df.head(10), use_container_width=True)

            st.subheader("Dataset Information")

            col1, col2 = st.columns(2)

            col1.metric("Total Rows", df.shape[0])
            col2.metric("Total Columns", df.shape[1])

            st.session_state.dataset = df

        except Exception as e:
            st.error(f"Unable to read dataset: {e}")


# ---------------- MODEL TRAINING ----------------

elif page == "Model Training":

    st.header("Ensemble Model Training")

    if "dataset" not in st.session_state:
        st.warning("Please upload a CSV dataset first.")

    else:

        df = st.session_state.dataset.copy()

        target = st.selectbox(
            "Select Target Column",
            df.columns
        )

        if st.button("Train Ensemble Model"):

            try:
                data = df.dropna(subset=[target]).copy()

                X = data.drop(columns=[target])
                y = data[target]

                # Keep numerical features only
                X = X.select_dtypes(include=[np.number])

                if X.empty:
                    st.error("No numerical feature columns found.")

                elif y.nunique() < 2:
                    st.error("At least two target classes are required.")

                else:
                    # Encode target labels
                    encoder = LabelEncoder()
                    y_encoded = encoder.fit_transform(y.astype(str))

                    # Remove rows with invalid feature values
                    valid = X.notna().all(axis=1)
                    X = X.loc[valid]
                    y_encoded = y_encoded[valid.to_numpy()]

                    if len(X) < 10:
                        st.error("Dataset is too small for training.")

                    else:
                        counts = pd.Series(y_encoded).value_counts()

                        if counts.min() < 2:
                            st.error(
                                "Each class needs at least 2 samples "
                                "for stratified training."
                            )
                        else:
                            X_train, X_test, y_train, y_test = (
                                train_test_split(
                                    X,
                                    y_encoded,
                                    test_size=0.2,
                                    random_state=42,
                                    stratify=y_encoded
                                )
                            )

                            scaler = StandardScaler()

                            X_train_scaled = scaler.fit_transform(X_train)
                            X_test_scaled = scaler.transform(X_test)

                            # Individual models
                            rf = RandomForestClassifier(
                                n_estimators=100,
                                random_state=42,
                                class_weight="balanced"
                            )

                            svm = SVC(
                                kernel="rbf",
                                probability=True,
                                class_weight="balanced",
                                random_state=42
                            )

                            knn = KNeighborsClassifier(n_neighbors=3)

                            # Ensemble Voting Classifier
                            model = VotingClassifier(
                                estimators=[
                                    ("random_forest", rf),
                                    ("svm", svm),
                                    ("knn", knn)
                                ],
                                voting="soft"
                            )

                            model.fit(X_train_scaled, y_train)

                            predictions = model.predict(X_test_scaled)

                            accuracy = accuracy_score(
                                y_test,
                                predictions
                            )

                            st.session_state.model = model
                            st.session_state.scaler = scaler
                            st.session_state.encoder = encoder
                            st.session_state.features = list(X.columns)

                            st.session_state.accuracy = accuracy

                            st.success("Model training completed!")

                            st.metric(
                                "Test Accuracy",
                                f"{accuracy * 100:.2f}%"
                            )

                            st.subheader("Classification Report")

                            report = classification_report(
                                y_test,
                                predictions,
                                labels=np.arange(len(encoder.classes_)),
                                target_names=encoder.classes_,
                                output_dict=True,
                                zero_division=0
                            )

                            st.dataframe(
                                pd.DataFrame(report).transpose(),
                                use_container_width=True
                            )

                            st.subheader("Confusion Matrix")

                            cm = confusion_matrix(
                                y_test,
                                predictions,
                                labels=np.arange(len(encoder.classes_))
                            )

                            fig, ax = plt.subplots()

                            ax.imshow(cm, cmap="Blues")
                            ax.set_title("ECG Classification Confusion Matrix")
                            ax.set_xlabel("Predicted")
                            ax.set_ylabel("Actual")

                            ax.set_xticks(
                                range(len(encoder.classes_))
                            )
                            ax.set_yticks(
                                range(len(encoder.classes_))
                            )

                            ax.set_xticklabels(
                                encoder.classes_,
                                rotation=45
                            )
                            ax.set_yticklabels(
                                encoder.classes_
                            )

                            for i in range(cm.shape[0]):
                                for j in range(cm.shape[1]):
                                    ax.text(
                                        j, i, cm[i, j],
                                        ha="center",
                                        va="center"
                                    )

                            st.pyplot(fig)

            except Exception as e:
                st.error(f"Training error: {e}")


# ---------------- PREDICTION ----------------

elif page == "Prediction":

    st.header("ECG Pattern Prediction")

    if st.session_state.model is None:

        st.warning("Train the model before making predictions.")

    else:

        st.info(
            "Enter numerical ECG features matching "
            "the uploaded training dataset."
        )

        values = {}

        for feature in st.session_state.features:

            values[feature] = st.number_input(
                feature,
                value=0.0,
                format="%.6f"
            )

        if st.button("Analyse ECG Features"):

            input_data = pd.DataFrame(
                [values],
                columns=st.session_state.features
            )

            scaled_input = st.session_state.scaler.transform(
                input_data
            )

            prediction = st.session_state.model.predict(
                scaled_input
            )

            result = st.session_state.encoder.inverse_transform(
                prediction
            )[0]

            st.subheader("Classification Result")

            st.success(f"Predicted Category: {result}")

            st.caption(
                "This prediction is based on the supplied numerical "
                "features. It is not a clinical ECG diagnosis."
            )


# ---------------- ABOUT PROJECT ----------------

elif page == "About Project":

    st.header("About CardioCluster")

    st.write("""
    CardioCluster is a Biomedical Engineering research project
    focused on intelligent ECG pattern classification.

    Technologies:
    - Python
    - Streamlit
    - NumPy
    - Pandas
    - Scikit-learn
    - Matplotlib

    Machine Learning Algorithms:
    - Random Forest
    - Support Vector Machine
    - K-Nearest Neighbors
    - Soft Voting Ensemble Classifier
    """)

    st.info(
        "Developed as an academic Biomedical Engineering project."
    )

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "CardioCluster | ECG Pattern Classification Research Prototype"
)
