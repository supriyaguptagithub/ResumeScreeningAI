# 📄 Resume Screening AI

An AI-powered web application that analyzes resumes and predicts job roles using Natural Language Processing (NLP) and Machine Learning.

---

## 🚀 Features

* 🔍 Resume Classification (Predicts job role)
* 📊 Confidence Score
* 🧠 Top 3 Role Predictions
* 🛠 Skill Extraction
* 📂 Skills Categorization (Data Science, Web Dev, etc.)
* 📈 Resume Score (out of 100)
* 💬 Feedback System
* 🎯 Job Description Matching
* ⚠️ Missing Skills Detection

---

## 🛠 Tech Stack

* Python
* Scikit-learn
* NLP (TF-IDF)
* Streamlit
* Pandas / NumPy

---

## 📂 Project Structure

Resume-Screening-AI/
│── First.py        # ML model & backend logic
│── app.py          # Streamlit UI
│── Resume.csv      # Dataset

---

## ▶️ How to Run Locally

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

---

## 💡 How It Works

1. Upload your resume (PDF)
2. Model extracts text and cleans it
3. TF-IDF converts text → numerical form
4. Logistic Regression predicts job role
5. Skills are extracted and categorized
6. Resume is scored and feedback is generated
7. If job description is provided:

   * Match score is calculated
   * Missing skills are identified

---

## 📊 Sample Output

* Predicted Role: Data Analyst
* Confidence: 82%
* Resume Score: 75/100
* Job Match Score: 65%
* Missing Skills: Power BI, Statistics

---

## 🚀 Future Improvements

* Use BERT for better NLP accuracy
* Add resume ranking system
* Deploy using cloud (Streamlit Cloud / Render)
* Add user authentication

---

## 👩‍💻 Author

**Supriya Gupta**

---

⭐ If you like this project, give it a star!
