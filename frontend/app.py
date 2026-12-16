import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from io import BytesIO
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# -------------------- PAGE SETTINGS --------------------

st.set_page_config(
    page_title="SCAMSHIELD | SMS Detector",
    page_icon="🛡️",
    layout="wide"
)


# -------------------- SIMPLE DESIGN --------------------

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0b1020 0%, #111a30 100%);
        color: #f4f6fb;
    }
    .main-title {
        font-size: 42px;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 0;
    }
    .sub-title {
        color: #aebbd1;
        font-size: 16px;
        margin-top: 4px;
    }
    .info-card {
        background: #18243b;
        border: 1px solid #2b3b59;
        padding: 18px;
        border-radius: 14px;
    }
    div[data-testid="stMetric"] {
        background: #18243b;
        border: 1px solid #2b3b59;
        padding: 14px;
        border-radius: 12px;
    }
    .small-note {
        color: #aebbd1;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)


# -------------------- LOAD DATASET --------------------

def load_dataset(file_bytes):
    """Read the tab-separated dataset used in the notebook."""
    # First, try the tab-separated format used in the project notebook
    try:
        data = pd.read_csv(
            BytesIO(file_bytes),
            sep="\t",
            header=None,
            names=["label", "message"],
            encoding="latin-1"
        )

        # Check that the file contains both message categories
        if set(data["label"].dropna().astype(str).str.lower().unique()).issubset(
            {"ham", "spam"}
        ) and data["message"].notna().any():
            return data[["label", "message"]]
    except Exception:
        pass

    # Also support the common CSV format with v1 and v2 columns
    try:
        data = pd.read_csv(BytesIO(file_bytes), encoding="latin-1")

        if "v1" in data.columns and "v2" in data.columns:
            data = data.rename(columns={"v1": "label", "v2": "message"})
        elif "label" not in data.columns or "message" not in data.columns:
            raise ValueError("The file must contain label and message columns.")

        return data[["label", "message"]]
    except Exception as error:
        raise ValueError(
            "Could not read this dataset. Please upload the project's "
            "tab-separated spam dataset."
        ) from error


# -------------------- TRAIN THE MODEL --------------------

@st.cache_resource
def train_model(file_bytes):
    # Load the messages from the dataset
    data = load_dataset(file_bytes)

    # Clean the labels and remove empty messages
    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data["message"] = data["message"].astype(str)
    data = data[data["label"].isin(["ham", "spam"])]
    data = data.dropna(subset=["message"])

    # Convert ham to 0 and spam to 1
    data["label"] = data["label"].map({"ham": 0, "spam": 1})

    # Separate messages and their correct labels
    X = data["message"]
    y = data["label"]

    # Split the dataset: 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Convert text messages into numbers
    vectorizer = CountVectorizer()
    X_train = vectorizer.fit_transform(X_train)
    X_test = vectorizer.transform(X_test)

    # Create and train the Decision Tree model
    model = DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)

    # Test the model and calculate its accuracy
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)

    return data, vectorizer, model, accuracy, matrix, y_test, predictions


# -------------------- APP HEADER --------------------

st.markdown('<p class="main-title">🛡️ SCAMSHIELD</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">SMS Spam Detection System | Powered by Machine Learning</p>',
    unsafe_allow_html=True
)

st.write("")
st.markdown("""
<div class="info-card">
    <b>Stay alert. Check before you trust.</b><br>
    Enter an SMS message and SCAMSHIELD will check whether it looks like
    a normal message (HAM) or a spam message.
</div>
""", unsafe_allow_html=True)


# -------------------- DATASET INPUT --------------------

st.sidebar.header("⚙️ Project Settings")
st.sidebar.write("Upload the SMS dataset used to train the model.")

uploaded_file = st.sidebar.file_uploader(
    "Upload spam.csv",
    type=["csv", "txt"]
)

# Use spam.csv from the GitHub repository if no file is uploaded
if uploaded_file is not None:
    dataset_bytes = uploaded_file.getvalue()
    dataset_name = uploaded_file.name
elif Path("spam.csv").exists():
    dataset_bytes = Path("spam.csv").read_bytes()
    dataset_name = "spam.csv"
else:
    dataset_bytes = None
    dataset_name = None
    st.warning(
        "Dataset not found. Upload **spam.csv** from the sidebar, "
        "or add it to the same GitHub repository as app.py."
    )
    st.stop()


# -------------------- MODEL RESULTS --------------------

try:
    data, vectorizer, model, accuracy, matrix, y_test, predictions = train_model(
        dataset_bytes
    )
except Exception as error:
    st.error(f"Dataset or training error: {error}")
    st.stop()

st.sidebar.success("Model trained successfully!")
st.sidebar.caption(f"Dataset: {dataset_name}")

st.write("")
st.subheader("📊 Model Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total SMS Messages", f"{len(data):,}")

with col2:
    st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

with col3:
    st.metric("Training Algorithm", "Decision Tree")


# -------------------- MESSAGE DETECTOR --------------------

st.write("")
st.subheader("🔍 Check an SMS Message")
st.write("Paste a message below and press **Check Message**.")

message = st.text_area(
    "Your SMS message",
    placeholder="Example: Congratulations! You have won a free prize. Call now...",
    height=130
)

if st.button("Check Message", type="primary", use_container_width=True):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        # Convert the entered message into numbers
        message_numbers = vectorizer.transform([message])

        # Predict the message category
        result = model.predict(message_numbers)

        if result[0] == 1:
            st.error("⚠️ SPAM MESSAGE DETECTED")
            st.write("This message looks like spam. Be careful with links, calls, and requests for personal information.")
        else:
            st.success("✅ HAM — NORMAL MESSAGE")
            st.write("The model classifies this message as normal. Still be careful with unexpected links or requests.")


# -------------------- DATASET INFORMATION --------------------

st.write("")
with st.expander("📁 View Dataset Information"):
    st.write("Message category counts:")
    counts = data["label"].map({0: "HAM", 1: "SPAM"}).value_counts()
    st.bar_chart(counts)
    st.write("Sample messages:")
    sample_data = data.copy()
    sample_data["label"] = sample_data["label"].map({0: "HAM", 1: "SPAM"})
    st.dataframe(sample_data.head(10), use_container_width=True)


# -------------------- MODEL PERFORMANCE --------------------

with st.expander("📈 View Model Performance"):
    st.write("Confusion Matrix")
    matrix_data = pd.DataFrame(
        matrix,
        index=["Actual HAM", "Actual SPAM"],
        columns=["Predicted HAM", "Predicted SPAM"]
    )
    st.dataframe(matrix_data, use_container_width=True)

    st.write("Classification Report")
    report = classification_report(
        y_test,
        predictions,
        target_names=["HAM", "SPAM"],
        output_dict=True,
        zero_division=0
    )
    st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)


# -------------------- FOOTER --------------------

st.write("")
st.markdown("---")
st.markdown(
    '<p class="small-note">SCAMSHIELD — Student Intro to AI Project | '
    'Decision Tree + CountVectorizer</p>',
    unsafe_allow_html=True
)
