import streamlit as st
import os
from groq import Groq
from typing import TypedDict, Annotated, Sequence
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
import json
import re

if 'groq_api_key' not in st.session_state:
    st.session_state.groq_api_key = ""

if 'resume_text' not in st.session_state:
    st.session_state.resume_text = ""

if 'job_description' not in st.session_state:
    st.session_state.job_description = ""

if 'questions' not in st.session_state:
    st.session_state.questions = []

if 'answers' not in st.session_state:
    st.session_state.answers = {}

if 'scores' not in st.session_state:
    st.session_state.scores = {}

if 'feedback' not in st.session_state:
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
    response = call_groq(prompt, "You are an expert resume parser. Extract structured information from resumes.")
    if response:
        try:
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass
    return {}

def analyze_job_description(job_text):
    prompt = f"""Analyze this job description and extract:
    1. Required Skills (technical and soft skills)
    2. Job Title
    3. Key Responsibilities
    4. Required Qualifications
    5. Preferred Qualifications
    6. Years of Experience required

    Job Description:
    {job_text}

    Return the information in this JSON format:
    {{
        "title": "",
        "required_skills": [],
        "responsibilities": [],
        "qualifications": [],
        "preferred_qualifications": "",
        "experience_required": ""
    }}
    """
    response = call_groq(prompt, "You are an expert job analyst. Extract key information from job descriptions.")
    if response:
        try:
            json_match = re.search(r'\{[\s\S]*\}', response)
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
    matching_skills = skill_gaps.get("matching", [])
    
    prompt = f"""Generate 10 interview questions for a candidate with this background:
    
    Resume Skills: {', '.join(resume_parsed.get('skills', []))}
    Job Description: {job_parsed.get('title', 'Position')}
    Required Skills: {', '.join(job_parsed.get('required_skills', []))}
    
    Missing Skills (focus on these): {', '.join(missing_skills[:5])}
    Matching Skills: {', '.join(matching_skills[:5])}
    
    Generate questions in these categories:
    1. Technical Questions (related to job required skills)
    2. Behavioral Questions (STAR method questions)
    3. Situational Questions (based on missing skills)
    4. General Questions (about the role/company)
    
    Return in JSON format:
    {{
        "technical": ["question 1", "question 2", "question 3"],
        "behavioral": ["question 1", "question 2", "question 3"],
        "situational": ["question 1", "question 2", "question 3"],
        "general": ["question 1", "question 2"]
    }}
    """
    response = call_groq(prompt, "You are an expert interview question generator. Create relevant, challenging questions.")
    if response:
        try:
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass
    return {
        "technical": ["Tell me about your experience with the required technical skills."],
        "behavioral": ["Tell me about a time you faced a challenge at work."],
        "situational": ["How would you handle a difficult situation?"],
        "general": ["Why do you want to work here?"]
    }

def evaluate_answer(question, answer, question_type="technical"):
    if not answer or len(answer.strip()) < 10:
        return {"score": 0, "feedback": "Please provide a more detailed answer."}
    
    prompt = f"""Evaluate this interview answer and provide a score and feedback.
    
    Question Type: {question_type}
    Question: {question}
    Answer: {answer}
    
    Evaluate based on:
    - Clarity and structure
    - Relevance to the question
    - Depth of content
    - For behavioral: STAR method adherence
    
    Return in JSON format:
    {{
        "score": 1-10,
        "strengths": ["strength 1", "strength 2"],
        "areas_for_improvement": ["area 1", "area 2"],
        "overall_feedback": "detailed feedback"
    }}
    """
    response = call_groq(prompt, "You are an expert interview coach. Provide constructive feedback.")
    if response:
        try:
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass
    return {"score": 5, "strengths": ["Answer provided"], "areas_for_improvement": ["Could be more detailed"], "overall_feedback": "Good attempt!"}

def main():
    st.set_page_config(
        page_title="AI Interview Coach",
        page_icon="🎯",
        layout="wide"
    )
    
    st.title("🎯 AI Interview Coach")
    st.markdown("**Prepare for your next interview with AI-powered practice!**")
    
    with st.sidebar:
        st.header("⚙️ Setup")
        api_key = st.text_input("Groq API Key", type="password", help="Get free API key from https://console.groq.com")
        if api_key:
            st.session_state.groq_api_key = api_key
            st.success("API Key set!")
        
        st.markdown("---")
        st.markdown("### 📋 Instructions")
        st.markdown("""
        1. Enter your Groq API Key
        2. Upload your resume (paste text)
        3. Paste the job description
        4. Generate interview questions
        5. Practice answering
        6. Get AI feedback & scores
        """)
    
    if not st.session_state.groq_api_key:
        st.warning("⚠️ Please enter your Groq API Key in the sidebar to get started!")
        st.info("Get a free API key at: https://console.groq.com")
        return
    
    tab1, tab2, tab3, tab4 = st.tabs(["📄 Resume & Job", "❓ Questions", "✍️ Practice", "📊 Dashboard"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📄 Your Resume")
            resume_text = st.text_area("Paste your resume text here:", 
                                       height=300,
                                       value=st.session_state.resume_text,
                                       placeholder="Paste your resume content...")
            if resume_text:
                st.session_state.resume_text = resume_text
        
        with col2:
            st.subheader("💼 Job Description")
            job_description = st.text_area("Paste the job description:",
                                           height=300,
                                           value=st.session_state.job_description,
                                           placeholder="Paste the job description...")
            if job_description:
                st.session_state.job_description = job_description
        
        if st.button("🔍 Analyze Resume & Job", type="primary", use_container_width=True):
            if not st.session_state.resume_text or not st.session_state.job_description:
                st.error("Please provide both resume and job description!")
            else:
                with st.spinner("Analyzing..."):
                    resume_parsed = parse_resume(st.session_state.resume_text)
                    job_parsed = analyze_job_description(st.session_state.job_description)
                    skill_gaps = identify_skill_gaps(resume_parsed, job_parsed)
                    
                    st.session_state.resume_parsed = resume_parsed
                    st.session_state.job_parsed = job_parsed
                    st.session_state.skill_gaps = skill_gaps
                    
                    st.success("Analysis complete!")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Match Score", f"{skill_gaps.get('match_percentage', 0)}%")
                    with col2:
                        st.metric("Matching Skills", len(skill_gaps.get('matching', [])))
                    with col3:
                        st.metric("Skills to Develop", len(skill_gaps.get('missing', [])))
                    
                    with st.expander("📊 Analysis Details"):
                        st.json(resume_parsed)
                        st.json(job_parsed)
                        st.json(skill_gaps)
    
    with tab2:
        st.subheader("❓ Generated Interview Questions")
        
        if 'resume_parsed' not in st.session_state:
            st.warning("Please analyze your resume and job description first!")
        else:
            if not st.session_state.questions:
                if st.button("🎯 Generate Questions", type="primary"):
                    with st.spinner("Generating personalized questions..."):
                        questions = generate_questions(
                            st.session_state.resume_parsed,
                            st.session_state.job_parsed,
                            st.session_state.skill_gaps
                        )
                        st.session_state.questions = questions
                        st.success("Questions generated!")
            else:
                questions = st.session_state.questions
                
                st.markdown("### Technical Questions")
                for i, q in enumerate(questions.get("technical", [])):
                    st.markdown(f"**{i+1}.** {q}")
                
                st.markdown("### Behavioral Questions (STAR Method)")
                for i, q in enumerate(questions.get("behavioral", [])):
                    st.markdown(f"**{i+1}.** {q}")
                
                st.markdown("### Situational Questions")
                for i, q in enumerate(questions.get("situational", [])):
                    st.markdown(f"**{i+1}.** {q}")
                
                st.markdown("### General Questions")
                for i, q in enumerate(questions.get("general", [])):
                    st.markdown(f"**{i+1}.** {q}")
                
                if st.button("🔄 Regenerate Questions"):
                    st.session_state.questions = []
                    st.rerun()
    
    with tab3:
        st.subheader("✍️ Practice Your Answers")
        
        if not st.session_state.questions:
            st.warning("Generate questions first!")
        else:
            question_type = st.selectbox("Question Category", 
                                         ["technical", "behavioral", "situational", "general"])
            
            questions_list = st.session_state.questions.get(question_type, [])
            selected_question = st.selectbox("Select a question:", questions_list)
            
            if selected_question:
                st.markdown(f"**Question:** {selected_question}")
                
                answer_key = f"{question_type}_{selected_question}"
                user_answer = st.text_area("Your answer:", 
                                          height=150,
                                          value=st.session_state.answers.get(answer_key, ""),
                                          placeholder="Type your answer here...")
                
                if st.button("📝 Submit Answer for Review", type="primary"):
                    if user_answer:
                        with st.spinner("Evaluating your answer..."):
                            result = evaluate_answer(selected_question, user_answer, question_type)
                            
                            st.session_state.answers[answer_key] = user_answer
                            st.session_state.scores[answer_key] = result.get("score", 0)
                            st.session_state.feedback[answer_key] = result
                            
                            score = result.get("score", 0)
                            col1, col2 = st.columns([1, 3])
                            with col1:
                                if score >= 8:
                                    st.success(f"⭐ Score: {score}/10")
                                elif score >= 5:
                                    st.warning(f"📊 Score: {score}/10")
                                else:
                                    st.error(f"📉 Score: {score}/10")
                            with col2:
                                st.markdown(f"**{result.get('overall_feedback', '')}**")
                            
                            with st.expander("📋 Detailed Feedback"):
                                st.markdown("**Strengths:**")
                                for s in result.get("strengths", []):
                                    st.write(f"✓ {s}")
                                st.markdown("**Areas for Improvement:**")
                                for a in result.get("areas_for_improvement", []):
                                    st.write(f"→ {a}")
    
    with tab4:
        st.subheader("📊 Your Progress Dashboard")
        
        if not st.session_state.scores:
            st.info("Practice answering questions to see your progress!")
        else:
            scores = list(st.session_state.scores.values())
            avg_score = sum(scores) / len(scores) if scores else 0
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Questions Answered", len(scores))
            with col2:
                st.metric("Average Score", f"{avg_score:.1f}/10")
            with col3:
                st.metric("Best Score", max(scores) if scores else 0)
            
            st.markdown("### 📈 Score Breakdown")
            for answer_key, score in st.session_state.scores.items():
                category = answer_key.split('_')[0]
                st.write(f"**{category.capitalize()}**: {score}/10")
            
            st.markdown("### 📝 Answered Questions")
            for answer_key, answer in st.session_state.answers.items():
                with st.expander(f"View Answer ({answer_key[:30]}...)"):
                    st.write(answer)
                    if answer_key in st.session_state.feedback:
                        feedback = st.session_state.feedback[answer_key]
                        st.write(f"**Score:** {feedback.get('score', 0)}/10")
                        st.write(f"**Feedback:** {feedback.get('overall_feedback', '')}")

if __name__ == "__main__":
    main()
