import json
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI

from src.evaluator import evaluate_resume
from src.jd_matcher import match_resume_with_jd
from src.rag import retrieve_context
from src.rewrite_engine import generate_rewrite_suggestions


load_dotenv()


def evaluation_tool(input_data: str) -> str:
    """
    Evaluate resume against JD.
    Input must be JSON string with resume_text, jd_text, structured_resume.
    """
    data = json.loads(input_data)

    result = evaluate_resume(
        resume_text=data["resume_text"],
        jd_text=data["jd_text"],
        structured_resume=data["structured_resume"]
    )

    return json.dumps(result, indent=2)


def jd_matching_tool(input_data: str) -> str:
    """
    Match resume skills with JD skills.
    Input must be JSON string with resume_text, jd_text, structured_resume.
    """
    data = json.loads(input_data)

    result = match_resume_with_jd(
        resume_text=data["resume_text"],
        jd_text=data["jd_text"],
        structured_resume=data["structured_resume"]
    )

    return json.dumps(result, indent=2)


def rag_tool(query: str) -> str:
    """
    Retrieve resume improvement guidelines using RAG.
    """
    result = retrieve_context(query, top_k=3)
    return json.dumps(result, indent=2)


def rewrite_tool(input_data: str) -> str:
    """
    Generate resume rewrite suggestions.
    Input must be JSON string with structured_resume and jd_text.
    """
    data = json.loads(input_data)

    result = generate_rewrite_suggestions(
        structured_resume=data["structured_resume"],
        jd_text=data["jd_text"]
    )

    return json.dumps(result, indent=2)


def build_llm_agent():
    """
    Builds LangChain 1.x agent using Gemini.
    """

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.2
    )

    tools = [
        evaluation_tool,
        jd_matching_tool,
        rag_tool,
        rewrite_tool
    ]

    system_prompt = """
You are an AI Resume Review Agent.

You must analyze a resume against a job description.

Use the available tools when needed:
1. evaluation_tool
2. jd_matching_tool
3. rag_tool
4. rewrite_tool

Important:
- First evaluate the resume.
- Then compare it with the job description.
- Then retrieve relevant resume improvement guidelines using RAG.
- Then generate rewrite suggestions.
- Finally provide a clear summary.

Do not invent unsupported claims.
Base your suggestions on tool outputs and retrieved context.
"""

    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=system_prompt
    )

    return agent


def langchain_resume_agent(resume_text, jd_text, structured_resume):
    """
    Runs the LangChain LLM agent.
    """

    agent = build_llm_agent()

    input_payload = {
        "resume_text": resume_text,
        "jd_text": jd_text,
        "structured_resume": structured_resume
    }

    message = f"""
Review this resume against the given job description.

Use this JSON input when calling tools:
{json.dumps(input_payload)}

Return:
1. Overall resume evaluation summary
2. JD matching summary
3. Missing skills
4. Weakest area
5. RAG-grounded improvement suggestions
6. Rewrite suggestions
"""

    response = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": message
                }
            ]
        }
    )

    final_message = response["messages"][-1].content

    return {
        "agent_output": final_message,
        "raw_messages": response["messages"]
    }