"""
AI Interview Coach - Google Colab Runner
Run this in Google Colab to get the app running
"""
# @title 🎯 AI Interview Coach - Colab Setup
# @markdown Run this cell to set up and launch the AI Interview Coach app!

# @markdown ---
# @markdown ### Step 1: Install Dependencies
!pip install streamlit langgraph langchain langchain-core langchain-community groq -q

# @markdown ---
# @markdown ### Step 2: Create the App File
import os

app_code = '''
import streamlit as st
import os
from groq import Groq
from typing import TypedDict, Annotated, Sequence
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
import json
import re

if "groq_api_key" not in st.session_state:
    st.session_state.groq_api_key = ""

if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""

if "job_description" not in st.session_state:
    st.session_state.job_description = ""

if "questions" not in st.session_state:
    st.session_state.questions = []

if "answers" not in st.session_state:
    st.session_state.answers = {}

if "scores" not in st.session_state:
    st.session_state.scores = {}

if "feedback" not in st.session_state:
    st.session_state.feedback = {}

class InterviewState(TypedDict):
    resume_text: str
    job_description: str
    skill_gaps: list
    questions: list
    answers: dict
    scores: dict
    feedback: dict
    messages: Sequence[BaseMessage]

def get_groq_client():
    if not st.session_state.groq_api_key:
        return None
    return Groq(api_key=st.session_state.groq_api_key)

def call_groq(prompt, system_prompt="You are a helpful AI assistant."):
    client = get_groq_client()
    if not client:
        return None
    
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=2000
        )
        return response.choices[0].message.content
    except Exception as e:
        st.error(f"Error calling Groq: {e}")
        return None

def parse_resume(resume_text):
    prompt = f"""Extract the following information from this resume:
    1. Name
    2. Email
    3. Phone
    4. Skills (list all technical and soft skills)
    5. Work Experience (list with job titles, companies, durations)
    6. Education (degrees, institutions, years)
    7. Summary/Objective

    Resume Text:
    {resume_text}

    Return the information in this JSON format:
    {{
        "name": "",
        "email": "",
        "phone": "",
        "skills": [],
        "experience": [],
        "education": [],
        "summary": ""
    }}
    """
    response = call_groq(prompt, "You are an expert resume parser.")
    if response:
        try:
            json_match = re.search(r'\\{[\\s\\S]*\\}', response)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass
    return {}

def analyze_job_description(job_text):
    prompt = f"""Analyze this job description and extract:
    1. Required Skills
    2. Job Title
    3. Key Responsibilities
    4. Required Qualifications

    Job Description:
    {job_text}

    Return in JSON format:
    {{
        "title": "",
        "required_skills": [],
        "responsibilities": [],
        "qualifications": []
    }}
    """
    response = call_groq(prompt, "You are an expert job analyst.")
    if response:
        try:
            json_match = re.search(r'\\{[\\s\\S]*\\}', response)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass
    return {}

def identify_skill_gaps(resume_parsed, job_parsed):
    resume_skills = set([s.lower() for s in resume_parsed.get("skills", [])])
    job_skills = set([s.lower() for s in job_parsed.get("required_skills", [])])
    
    missing_skills = job_skills - resume_skills
    matching_skills = job_skills & resume_skills
    
    return {
        "missing": list(missing_skills),
        "matching": list(matching_skills),
        "missing_count": len(missing_skills),
        "match_percentage": round(len(matching_skills) / len(job_skills) * 100, 1) if job_skills else 0
    }

def generate_questions(resume_parsed, job_parsed, skill_gaps):
    missing_skills = skill_gaps.get("missing", [])
    
    prompt = f"""Generate 10 interview questions.
    Resume Skills: {resume_parsed.get("skills", [])}
    Job Title: {job_parsed.get("title", "Position")}
    Required Skills: {job_parsed.get("required_skills", [])}
    Missing Skills: {missing_skills[:5]}
    
    Categories: technical, behavioral, situational, general
    Return JSON: {{"technical": [], "behavioral": [], "situational": [], "general": []}}
    """
    response = call_groq(prompt, "You are an expert interview question generator.")
    if response:
        try:
            json_match = re.search(r'\\{[\\s\\S]*\\}', response)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass
    return {"technical": [], "behavioral": [], "situational": [], "general": []}

def evaluate_answer(question, answer, question_type="technical"):
    if not answer or len(answer.strip()) < 10:
        return {"score": 0, "feedback": "Please provide a more detailed answer."}
    
    prompt = f"""Evaluate this answer.
    Question Type: {question_type}
    Question: {question}
    Answer: {answer}
    
    Return JSON: {{"score": 1-10, "strengths": [], "areas_for_improvement": [], "overall_feedback": ""}}
    """
    response = call_groq(prompt, "You are an expert interview coach.")
    if response:
        try:
            json_match = re.search(r'\\{[\\s\\S]*\\}', response)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass
    return {"score": 5, "strengths": ["Answer provided"], "areas_for_improvement": ["Could be more detailed"], "overall_feedback": "Good attempt!"}

def main():
    st.set_page_config(page_title="AI Interview Coach", page_icon="🎯", layout="wide")
    st.title("🎯 AI Interview Coach")
    
    with st.sidebar:
        st.header("⚙️ Setup")
        api_key = st.text_input("Groq API Key", type="password", help="Get free from https://console.groq.com")
        if api_key:
            st.session_state.groq_api_key = api_key
            st.success("API Key set!")
    
    if not st.session_state.groq_api_key:
        st.warning("⚠️ Please enter your Groq API Key in the sidebar!")
        return
    
    tab1, tab2, tab3, tab4 = st.tabs(["📄 Resume & Job", "❓ Questions", "✍️ Practice", "📊 Dashboard"])
    
    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📄 Your Resume")
            resume_text = st.text_area("Paste resume:", height=300, value=st.session_state.resume_text)
            if resume_text:
                st.session_state.resume_text = resume_text
        with col2:
            st.subheader("💼 Job Description")
            job_description = st.text_area("Paste job description:", height=300, value=st.session_state.job_description)
            if job_description:
                st.session_state.job_description = job_description
        
        if st.button("🔍 Analyze", type="primary"):
            if st.session_state.resume_text and st.session_state.job_description:
                with st.spinner("Analyzing..."):
                    resume_parsed = parse_resume(st.session_state.resume_text)
                    job_parsed = analyze_job_description(st.session_state.job_description)
                    skill_gaps = identify_skill_gaps(resume_parsed, job_parsed)
                    st.session_state.resume_parsed = resume_parsed
                    st.session_state.job_parsed = job_parsed
                    st.session_state.skill_gaps = skill_gaps
                    st.success("Done!")
                    st.metric("Match", f'{skill_gaps.get("match_percentage", 0)}%')
    
    with tab2:
        st.subheader("❓ Questions")
        if "resume_parsed" not in st.session_state:
            st.warning("Analyze first!")
        else:
            if not st.session_state.questions:
                if st.button("🎯 Generate"):
                    with st.spinner("Generating..."):
                        st.session_state.questions = generate_questions(
                            st.session_state.resume_parsed,
                            st.session_state.job_parsed,
                            st.session_state.skill_gaps
                        )
            else:
                for cat, qs in st.session_state.questions.items():
                    st.markdown(f"### {cat.capitalize()}")
                    for q in qs:
                        st.write(f"- {q}")
    
    with tab3:
        st.subheader("✍️ Practice")
        if not st.session_state.questions:
            st.warning("Generate questions first!")
        else:
            qtype = st.selectbox("Category", ["technical", "behavioral", "situational", "general"])
            qs = st.session_state.questions.get(qtype, [])
            selected = st.selectbox("Question", qs)
            if selected:
                ans = st.text_area("Your answer:", height=150)
                if st.button("Submit"):
                    with st.spinner("Evaluating..."):
                        result = evaluate_answer(selected, ans, qtype)
                        st.session_state.answers[selected] = ans
                        st.session_state.scores[selected] = result.get("score", 0)
                        st.session_state.feedback[selected] = result
                        st.success(f"Score: {result.get('score', 0)}/10")
    
    with tab4:
        st.subheader("📊 Dashboard")
        if st.session_state.scores:
            scores = list(st.session_state.scores.values())
            st.metric("Avg Score", f"{sum(scores)/len(scores):.1f}/10")
            for q, s in st.session_state.scores.items():
                st.write(f"{q[:50]}... : {s}/10")

if __name__ == "__main__":
    main()
'''

os.makedirs('/content', exist_ok=True)
with open('/content/app.py', 'w') as f:
    f.write(app_code)

print("✅ App file created at /content/app.py")

# @markdown ---
# @markdown ### Step 3: Launch the App

# @markdown Run this command to start Streamlit:
print("\n🚀 To launch the app, run:")
print("!streamlit run /content/app.py --server.port 8501")
