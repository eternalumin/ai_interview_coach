# 🎯 AI Interview Coach

An AI-powered interview preparation tool that analyzes resumes and job descriptions to generate personalized mock interview questions with feedback and scoring.

## Features

- 📄 **Resume Parsing** - Extract structured information from resumes
- 💼 **Job Description Analysis** - Analyze job requirements and skills
- 🔍 **Skill Gap Identification** - Compare resume vs job requirements
- ❓ **Smart Question Generation** - Generate technical, behavioral, situational, and general questions
- ✍️ **Answer Evaluation** - Get AI-powered feedback and scoring
- 📊 **Progress Dashboard** - Track your improvement over time

## Tech Stack

- **LangGraph** - Agent orchestration and workflow
- **Streamlit** - Web UI
- **Groq** - Fast LLM inference (Llama 3.3)
- **Python** - Core language

## Installation

### Local Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/ai_interview_coach.git
cd ai_interview_coach

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up Groq API key
export GROQ_API_KEY="your-api-key-here"

# Run the app
streamlit run app.py
```

### Google Colab Setup

```python
# Install dependencies
!pip install streamlit langgraph langchain langchain-core langchain-community groq

# Run Streamlit
!npx streamlit run app.py --server.port 8501
```

## Getting Started

1. **Get a Groq API Key**:
   - Visit [console.groq.com](https://console.groq.com)
   - Create a free account
   - Generate an API key

2. **Prepare Your Materials**:
   - Have your resume ready (paste as text)
   - Find a job description you want to practice for

3. **Start Practicing**:
   - Enter your Groq API key in the sidebar
   - Paste your resume text
   - Paste the job description
   - Click "Analyze Resume & Job"
   - Generate questions
   - Practice answering
   - Get AI feedback!

## Project Structure

```
ai_interview_coach/
├── app.py                      # Main Streamlit application
├── agents/
│   └── langgraph_workflow.py   # LangGraph agent workflow
├── utils/
│   └── __init__.py             # Utility functions
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## How It Works

### LangGraph Workflow

```
┌──────────────┐   ┌──────────────┐   ┌──────────────┐
│Parse Resume  │ → │Analyze Job   │ → │Identify Gaps │
└──────────────┘   └──────────────┘   └──────────────┘
                                                  │
                                                  ▼
                                         ┌──────────────┐
                                         │Generate      │
                                         │Questions     │
                                         └──────────────┘
```

### Evaluation Flow

```
User Answer → Evaluate → Score (1-10) + Feedback + Improvements
```

## Demo

Watch the demo to see how it works:
[Add your demo video link here]

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License

## Acknowledgments

- [LangGraph](https://langchain-ai.github.io/langgraph/) - For the agent framework
- [Groq](https://groq.com/) - For fast LLM inference
- [Streamlit](https://streamlit.io/) - For the web UI

---

Made with ❤️ for interview preparation
