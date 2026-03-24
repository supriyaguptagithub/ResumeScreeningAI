import streamlit as st
from First import predict_resume

st.set_page_config(page_title="Resume AI", page_icon="📄")

st.title("📄 Resume Screening AI")

uploaded_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
job_desc = st.text_area("Paste Job Description (Optional)")

# 👉 ONLY run when file is uploaded
if uploaded_file is not None:

    prediction, confidence, top_roles, skills, skill_categories, score, feedback, match_score, missing_skills = predict_resume(uploaded_file, job_desc)

    st.success(f"Predicted Role: {prediction}")
    st.info(f"Confidence: {confidence:.2f}%")

    st.markdown("---")

    st.subheader("Top 3 Predictions")
    for role, prob in top_roles:
        st.write(f"{role.replace('-', ' ').title()}: {prob}%")

    st.markdown("---")

    st.subheader("Extracted Skills")
    st.write(skills)

    st.subheader("Skills by Category")
    for category, skill_list in skill_categories.items():
        st.write(f"{category}: {', '.join(skill_list)}")

    st.markdown("---")

    st.subheader("Resume Score")
    st.write(f"{score}/100")

    st.subheader("Feedback")
    st.write(feedback)

    st.markdown("---")

    if match_score is not None:
        st.subheader("Job Match Score")
        st.write(f"{match_score:.2f}%")

    st.subheader("Missing Skills")
    if missing_skills:
        st.write(missing_skills)
    else:
        st.write("No major skills missing 🎉")