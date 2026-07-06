from langchain.tools import tool

from src.evaluator import evaluate_resume
from src.jd_matcher import match_resume_with_jd
from src.rag import retrieve_context
from src.rewrite_engine import generate_rewrite_suggestions
from src.explainability import generate_explainability_report


@tool
def evaluate_resume_tool(resume_text: str, jd_text: str, structured_resume: dict):
    """
    Evaluate a resume against a job description.
    Returns overall score and score breakdown.
    """
    return evaluate_resume(
        resume_text=resume_text,
        jd_text=jd_text,
        structured_resume=structured_resume
    )


@tool
def jd_matching_tool(resume_text: str, jd_text: str, structured_resume: dict):
    """
    Compare resume with the job description.
    Returns strong matches, partial matches and missing skills.
    """
    return match_resume_with_jd(
        resume_text=resume_text,
        jd_text=jd_text,
        structured_resume=structured_resume
    )


@tool
def rag_retrieval_tool(query: str):
    """
    Retrieve resume-writing guidelines using RAG.
    """
    return retrieve_context(query, top_k=3)


@tool
def rewrite_tool(structured_resume: dict, jd_text: str):
    """
    Generate rewrite suggestions for resume bullets.
    """
    return generate_rewrite_suggestions(
        structured_resume,
        jd_text
    )


@tool
def explainability_tool(feedback_items, rag_context, weak_area):
    """
    Generate explainability report.
    """
    return generate_explainability_report(
        feedback_items=feedback_items,
        rag_context=rag_context,
        weak_area=weak_area
    )