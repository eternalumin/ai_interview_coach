"""
LangGraph Workflow for AI Interview Coach
This module implements the agentic workflow using LangGraph
"""
from typing import TypedDict, Annotated, Sequence, Union
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_groq import ChatGroq
import json
import re

class InterviewState(TypedDict):
    resume_text: str
    job_description: str
    resume_parsed: dict
    job_parsed: dict
    skill_gaps: dict
    questions: dict
    current_question: str
    current_answer: str
    evaluation: dict
    messages: Annotated[Sequence[BaseMessage], "messages"]
    step: str

def create_interview_graph(llm: ChatGroq):
    """
    Create a LangGraph workflow for the interview coach
    """
    
    def parse_resume_node(state: InterviewState) -> InterviewState:
        """Parse resume text and extract structured information"""
        resume_text = state["resume_text"]
        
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
        
        response = llm.invoke(prompt)
        content = response.content if hasattr(response, 'content') else str(response)
        
        try:
            json_match = re.search(r'\{[\s\S]*\}', content)
            if json_match:
                resume_parsed = json.loads(json_match.group())
            else:
                resume_parsed = {}
        except:
            resume_parsed = {}
        
        return {
            **state,
            "resume_parsed": resume_parsed,
            "step": "resume_parsed"
        }
    
    def analyze_job_node(state: InterviewState) -> InterviewState:
        """Analyze job description"""
        job_text = state["job_description"]
        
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
        
        response = llm.invoke(prompt)
        content = response.content if hasattr(response, 'content') else str(response)
        
        try:
            json_match = re.search(r'\{[\s\S]*\}', content)
            if json_match:
                job_parsed = json.loads(json_match.group())
            else:
                job_parsed = {}
        except:
            job_parsed = {}
        
        return {
            **state,
            "job_parsed": job_parsed,
            "step": "job_parsed"
        }
    
    def identify_gaps_node(state: InterviewState) -> InterviewState:
        """Identify skill gaps between resume and job"""
        resume_skills = set([s.lower() for s in state["resume_parsed"].get("skills", [])])
        job_skills = set([s.lower() for s in state["job_parsed"].get("required_skills", [])])
        
        missing_skills = job_skills - resume_skills
        matching_skills = job_skills & resume_skills
        
        skill_gaps = {
            "missing": list(missing_skills),
            "matching": list(matching_skills),
            "missing_count": len(missing_skills),
            "match_percentage": round(len(matching_skills) / len(job_skills) * 100, 1) if job_skills else 0
        }
        
        return {
            **state,
            "skill_gaps": skill_gaps,
            "step": "gaps_identified"
        }
    
    def generate_questions_node(state: InterviewState) -> InterviewState:
        """Generate interview questions based on resume and job"""
        resume_parsed = state["resume_parsed"]
        job_parsed = state["job_parsed"]
        skill_gaps = state["skill_gaps"]
        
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
        
        response = llm.invoke(prompt)
        content = response.content if hasattr(response, 'content') else str(response)
        
        try:
            json_match = re.search(r'\{[\s\S]*\}', content)
            if json_match:
                questions = json.loads(json_match.group())
            else:
                questions = {"technical": [], "behavioral": [], "situational": [], "general": []}
        except:
            questions = {"technical": [], "behavioral": [], "situational": [], "general": []}
        
        return {
            **state,
            "questions": questions,
            "step": "questions_generated"
        }
    
    def evaluate_answer_node(state: InterviewState) -> InterviewState:
        """Evaluate user answer to a question"""
        question = state["current_question"]
        answer = state["current_answer"]
        question_type = state.get("question_type", "technical")
        
        if not answer or len(answer.strip()) < 10:
            evaluation = {
                "score": 0,
                "feedback": "Please provide a more detailed answer.",
                "strengths": [],
                "areas_for_improvement": ["Answer too short"]
            }
        else:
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
            
            response = llm.invoke(prompt)
            content = response.content if hasattr(response, 'content') else str(response)
            
            try:
                json_match = re.search(r'\{[\s\S]*\}', content)
                if json_match:
                    evaluation = json.loads(json_match.group())
                else:
                    evaluation = {"score": 5, "strengths": ["Answer provided"], "areas_for_improvement": ["Could be more detailed"], "overall_feedback": "Good attempt!"}
            except:
                evaluation = {"score": 5, "strengths": ["Answer provided"], "areas_for_improvement": ["Could be more detailed"], "overall_feedback": "Good attempt!"}
        
        return {
            **state,
            "evaluation": evaluation,
            "step": "evaluated"
        }
    
    workflow = StateGraph(InterviewState)
    
    workflow.add_node("parse_resume", parse_resume_node)
    workflow.add_node("analyze_job", analyze_job_node)
    workflow.add_node("identify_gaps", identify_gaps_node)
    workflow.add_node("generate_questions", generate_questions_node)
    workflow.add_node("evaluate_answer", evaluate_answer_node)
    
    workflow.set_entry_point("parse_resume")
    workflow.add_edge("parse_resume", "analyze_job")
    workflow.add_edge("analyze_job", "identify_gaps")
    workflow.add_edge("identify_gaps", "generate_questions")
    workflow.add_edge("generate_questions", END)
    
    return workflow.compile()

def run_interview_workflow(llm: ChatGroq, resume_text: str, job_description: str):
    """
    Run the complete interview preparation workflow
    """
    graph = create_interview_graph(llm)
    
    initial_state = {
        "resume_text": resume_text,
        "job_description": job_description,
        "resume_parsed": {},
        "job_parsed": {},
        "skill_gaps": {},
        "questions": {},
        "current_question": "",
        "current_answer": "",
        "evaluation": {},
        "messages": [],
        "step": "started"
    }
    
    result = graph.invoke(initial_state)
    return result
