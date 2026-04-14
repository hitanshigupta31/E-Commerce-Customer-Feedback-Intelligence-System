import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
import re
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Customer Feedback System", layout="wide")

st.markdown(
    "<h1 style='text-align: center;'>🧠E-Commerce Customer Feedback Intelligence System</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center;'>Analyze customer reviews (Sentiment + Issue + Suggestions)</p>",
    unsafe_allow_html=True
)

try:
    df = pd.read_csv("dataset.csv")
except:
    st.error("❌ dataset.csv not found. Please keep it in the same folder.")
    st.stop()


df.dropna(inplace=True)
df["review"] = df["review"].astype(str)

if "history" not in st.session_state:
    st.session_state.history = []

vectorizer = TfidfVectorizer(ngram_range=(1,2))
X = vectorizer.fit_transform(df["review"])

sentiment_model = LogisticRegression(max_iter=200)
sentiment_model.fit(X, df["sentiment"])

X_train, X_test, y_train, y_test = train_test_split(
    X, df["sentiment"], test_size=0.2, random_state=42
)

temp_model = LogisticRegression(max_iter=200)
temp_model.fit(X_train, y_train)

pred = temp_model.predict(X_test)
accuracy = accuracy_score(y_test, pred)

st.sidebar.markdown("### 📈 Model Performance")
st.sidebar.write(f"Accuracy: {round(accuracy*100, 2)}%")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

def extract_keywords(text):
    words = clean_text(text).split()
    stopwords = ["the", "is", "and", "was", "for", "this", "very", "but"]
    words = [w for w in words if w not in stopwords]
    freq = Counter(words)
    return [w for w, _ in freq.most_common(3)]

def detect_multiple_issues(text):
    text = text.lower()
    issues = []

    if any(word in text for word in ["delivery", "late", "delay"]):
        issues.append("delivery")

    if any(word in text for word in ["quality", "damaged", "bad"]):
        issues.append("quality")

    if any(word in text for word in ["price", "expensive", "cost", "high"]):
        issues.append("price")

    if any(word in text for word in ["service", "support", "help"]):
        issues.append("service")

    return issues
# issue_counts = {i: issues.count(i) for i in issues}

# if issue_counts:
#     st.markdown("### 📊 Issue Distribution")

#     fig, ax = plt.subplots()
#     ax.bar(issue_counts.keys(), issue_counts.values())
#     ax.set_xlabel("Issues")
#     ax.set_ylabel("Count")
#     ax.set_title("Detected Issues")

#     st.pyplot(fig)
def suggest_action(issue):
    actions = {
        "delivery": "🚚 Improve delivery speed and tracking",
        "quality": "📦 Improve product quality control",
        "price": "💰 Review pricing or give discounts",
        "service": "📞 Improve customer support response"
    }
    return actions.get(issue, "No suggestion")

st.markdown("""
<style>
.stButton button {
    width: 100%;
    height: 3em;
    border-radius: 8px;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

col1, col2 = st.columns([1, 1.2])

with col1:
    st.markdown("## 📝 Input")

    issue_option = st.selectbox(
        "Select Issue Type",
        ["Auto Detect", "Delivery", "Quality", "Price", "Service"]
    )

    review = st.text_area("Enter Customer Review")

    analyze_btn = st.button("Analyze Review")

with col2:
    st.markdown("## 📊 Analysis")

    if analyze_btn:
        if review.strip() == "":
            st.warning("Please enter a review")
        else:
            review_vec = vectorizer.transform([review])

            sentiment = sentiment_model.predict(review_vec)[0]

            # MULTI-ISSUE LOGIC
            if issue_option == "Auto Detect":
                issues = detect_multiple_issues(review)
                if not issues:
                    issues = ["general"]
            else:
                issues = [issue_option.lower()]

            keywords = extract_keywords(review)
            st.session_state.history.append({
                "review": review,
                "sentiment": sentiment,
                "issues": ", ".join(issues)
            })

            st.markdown("### Result")

            # Sentiment
            if sentiment == "positive":
                st.success(f"🟢 Sentiment: {sentiment.upper()}")
            elif sentiment == "negative":
                st.error(f"🔴 Sentiment: {sentiment.upper()}")
            else:
                st.warning(f"🟡 Sentiment: {sentiment.upper()}")

            # Issues
            st.markdown("### 🏷️ Issue Categories")
            for i in issues:
                st.info(i.upper())

            # Keywords
            st.markdown("### 🔑 Key Insights")
            for k in keywords:
                st.markdown(
                    f"<span style='font-size:18px;'>👉 {k}</span>",
                    unsafe_allow_html=True
                )

            # Suggestions
            st.markdown("### 💡 Suggested Actions")
            for i in issues:
                st.success(suggest_action(i))
st.markdown("### 🕘 Previous Reviews")

for item in st.session_state.history[-5:]:
    st.markdown(f"""
    <div style="font-size:14px; line-height:1.4;">
        <b>Review:</b> {item['review']}<br>
        <b>Sentiment:</b> {item['sentiment']}<br>
        <b>Issues:</b> {item['issues']}
    </div>
    <hr style="margin:8px 0;">
    """, unsafe_allow_html=True)

if st.session_state.history:
    issues_all = []

    # Collect issues
    for item in st.session_state.history:
        issues_all.extend(item["issues"].split(", "))

    # Count frequency
    issue_counts = {
        issue: issues_all.count(issue)
        for issue in set(issues_all)
    }

    # 🔥 Assign colors based on frequency
    colors = []
    for count in issue_counts.values():
        if count > 4:
            colors.append("red")      # High
        elif count >= 2:
            colors.append("yellow")   # Medium
        else:
            colors.append("green")    # Low

    st.markdown("### 📊 Issue Analysis (E-Commerce Insights)")

    fig, ax = plt.subplots(figsize=(4.5, 3))

    ax.bar(issue_counts.keys(), issue_counts.values(), color=colors)

    ax.set_title("Most Reported Issues", fontsize=10)
    ax.tick_params(labelsize=9)

    # Center graph
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        st.pyplot(fig, use_container_width=False)

st.markdown("---")
st.caption("ML-based Customer Feedback System with Multi-Issue Detection")