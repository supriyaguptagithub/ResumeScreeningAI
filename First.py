import re
import nltk
import pandas as pd
import PyPDF2

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity

# Download stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# -------------------------------
# Text Cleaning
# -------------------------------
def clean_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', str(text))
    text = text.lower()
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("Resume.csv")
print("Columns:", df.columns)

resume_texts = df['Resume_str'].apply(clean_text)
y = df['Category']

# -------------------------------
# TF-IDF
# -------------------------------
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(resume_texts)

# -------------------------------
# Train Model
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# -------------------------------
# Accuracy
# -------------------------------
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# -------------------------------
# PDF Extraction
# -------------------------------
def extract_text_from_pdf(file):
    pdf = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf.pages:
        if page.extract_text():
            text += page.extract_text()
    return text

# -------------------------------
# Skills Dictionary
# -------------------------------
skills_dict = {
    "Data Science": [
        "python", "machine learning", "deep learning", "nlp",
        "pandas", "numpy", "tensorflow", "scikit learn"
    ],
    "Data Analyst": [
        "sql", "excel", "power bi", "tableau", "statistics",
        "data analysis"
    ],
    "Web Development": [
        "html", "css", "javascript", "react", "node js",
        "express", "bootstrap"
    ],
    "Backend Development": [
        "java", "spring", "django", "flask", "api",
        "mongodb", "mysql"
    ],
    "Frontend Development": [
        "html", "css", "javascript", "react", "angular"
    ],
    "DevOps": [
        "docker", "kubernetes", "aws", "azure", "ci cd"
    ],
    "HR": [
        "recruitment", "talent acquisition", "employee engagement"
    ],
    "Marketing": [
        "seo", "digital marketing", "content marketing", "social media"
    ],
    "Sales": [
        "lead generation", "crm", "salesforce", "negotiation"
    ]
}

# -------------------------------
# Skill Extraction
# -------------------------------
def extract_skills(text):
    found_skills = []
    skill_categories = {}

    for category, skills in skills_dict.items():
        matched = [skill for skill in skills if f" {skill} " in f" {text} "]
        if matched:
            skill_categories[category] = matched
            found_skills.extend(matched)

    return found_skills, skill_categories

# -------------------------------
# Score + Feedback
# -------------------------------
def calculate_score(skills):
    return min(len(skills) * 5, 100)

def generate_feedback(score):
    if score > 80:
        return "Strong resume! Well optimized."
    elif score > 50:
        return "Good resume, but can improve with more relevant skills."
    else:
        return "Needs improvement. Add more skills and projects."

# -------------------------------
# FINAL FUNCTION
# -------------------------------
def predict_resume(file, job_desc=None):
    text = extract_text_from_pdf(file)
    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned])

    # Prediction
    prediction = model.predict(vector)[0]

    # Confidence
    probs = model.predict_proba(vector)[0]
    confidence = max(probs) * 100

    # Top 3 roles
    classes = model.classes_
    top_indices = probs.argsort()[-3:][::-1]
    top_roles = [(classes[i], round(probs[i]*100, 2)) for i in top_indices]

    # Skills
    skills, skill_categories = extract_skills(cleaned)

    # Score
    score = calculate_score(skills)

    # Feedback
    feedback = generate_feedback(score)

    # Job Matching + Missing Skills
    match_score = None
    missing_skills = []

    if job_desc and job_desc.strip():
        jd_clean = clean_text(job_desc)
        jd_vector = vectorizer.transform([jd_clean])
        match_score = cosine_similarity(vector, jd_vector)[0][0] * 100

        jd_skills, _ = extract_skills(jd_clean)
        missing_skills = list(set(jd_skills) - set(skills))

    return prediction, confidence, top_roles, skills, skill_categories, score, feedback, match_score, missing_skills