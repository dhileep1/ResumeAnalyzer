import streamlit as st
import PyPDF2
import spacy
import subprocess
import sys
import google.generativeai as genai

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")

def extract_text_from_pdf(uploaded_file):
    reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text

def extract_keywords(text):
    doc = nlp(text)
    keywords = set()
    for token in doc:
        if token.pos_ in ["NOUN", "PROPN"] and not token.is_stop and len(token.text) > 2:
            keywords.add(token.text.lower())
    return keywords

def calculate_match(resume_text, jd_text):
    resume_kw = extract_keywords(resume_text)
    jd_kw = extract_keywords(jd_text)
    
    if not jd_kw:
        return 0, set(), set()
        
    matched = resume_kw.intersection(jd_kw)
    missing = jd_kw.difference(resume_kw)
    score = (len(matched) / len(jd_kw)) * 100
    
    return round(score, 2), matched, missing

def ai_analysis(resume_text, jd_text, api_key, keyword_score, missing_keywords):
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-2.5-flash')
    
    missing_str = ", ".join(missing_keywords) if missing_keywords else "None"
    
    prompt = f"""
    Act as an expert technical recruiter. Analyze the given resume against the job description.
    Our preliminary keyword analysis gave a match score of {keyword_score}% and identified the following missing skills from the job description: {missing_str}.
    
    Taking this keyword analysis into account, provide a comprehensive review with the following:
    1. Overall Match Score (percentage)
    2. Key skills matched
    3. Missing skills (expand on our preliminary list if needed)
    4. Actionable suggestions for the candidate to improve their resume and learn these missing skills.
    
    Job Description:
    {jd_text}
    
    Resume:
    {resume_text}
    """
    
    response = model.generate_content(prompt)
    return response.text

st.set_page_config(page_title="Resume Analyzer & Job Matcher", layout="wide")

st.title("Resume Analyzer & Job Matcher")

DEFAULT_JDS = {
    "Select a Job Description": "",
    "Software Engineer (Python Backend)": "We are looking for a Software Engineer with strong Python backend skills. Experience with Django, FastAPI, or Flask is required. Knowledge of databases like PostgreSQL, MongoDB, and caching with Redis. Must know Git, Docker, and AWS.",
    "Data Scientist": "Seeking a Data Scientist experienced in Python, Machine Learning, scikit-learn, Pandas, and NumPy. Familiarity with Deep Learning frameworks like TensorFlow or PyTorch. Strong statistics and SQL skills.",
    "Frontend Developer (React)": "Looking for a Frontend Developer proficient in React.js, JavaScript, HTML, CSS. Experience with Redux, TailwindCSS, and RESTful APIs. Knowledge of testing frameworks like Jest is a plus."
}

st.sidebar.header("Analysis Modes")
mode = st.sidebar.radio("Select Mode", ["Keyword Analysis", "AI Mode"])

if mode == "AI Mode":
    api_key = st.sidebar.text_input("Enter Google Gemini API Key", type="password")

st.header("Step 1: Provided Job Description")
selected_jd_title = st.selectbox("Choose a sample Job Description...", list(DEFAULT_JDS.keys()))

jd_text_input = st.text_area("Or paste your own Job Description here", value=DEFAULT_JDS[selected_jd_title], height=150)

st.header("Step 2: Upload Resume")
uploaded_file = st.file_uploader("Upload your resume (PDF or TXT)", type=["pdf", "txt"])

if st.button("Analyze Resume"):
    if not jd_text_input.strip():
        st.error("Please provide a Job Description.")
    elif not uploaded_file:
        st.error("Please upload a resume.")
    else:
        if uploaded_file.type == "application/pdf":
            resume_text = extract_text_from_pdf(uploaded_file)
        else:
            resume_text = uploaded_file.read().decode("utf-8")
            
        if mode == "Keyword Analysis":
            st.subheader("Results: Keyword Analysis (spaCy)")
            score, matched, missing = calculate_match(resume_text, jd_text_input)
            
            st.metric(label="Match Score", value=f"{score}%")
            
            col1, col2 = st.columns(2)
            with col1:
                st.success("Matched Keywords")
                for m in matched:
                    st.write(f"- {m.capitalize()}")
                    
            with col2:
                st.error("Missing Keywords")
                for m in missing:
                    st.write(f"- {m.capitalize()}")
                    
            if score < 50:
                st.warning("Your resume needs significant improvement to match this role. Consider adding the missing keywords.")
            elif score < 80:
                st.info("Good match, but there is room for improvement.")
            else:
                st.snow()
                st.success("Excellent match!")
                
        elif mode == "AI Mode":
            if not api_key:
                st.error("API Key is required for AI Mode. Please enter in the sidebar.")
            else:
                st.subheader("Results: AI Analysis (Gemini)")
                with st.spinner("Analyzing..."):
                    try:
                        score, matched, missing = calculate_match(resume_text, jd_text_input)
                        result = ai_analysis(resume_text, jd_text_input, api_key, score, missing)
                        st.markdown(result)
                    except Exception as e:
                        st.error(f"Error during AI analysis: {e}")
