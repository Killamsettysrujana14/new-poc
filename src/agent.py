from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from src.evaluator import evaluate_resume
from src.jd_matcher import match_resume_with_jd
from src.rag import retrieve_context
from src.rewrite_engine import generate_rewrite_suggestions
from src.explainability import generate_explainability_report


load_dotenv()


def decide_evaluation_plan(structured_resume):
    plan = []

    if structured_resume.get("skills"):
        plan.append("Evaluate skills against job description")
    else:
        plan.append("Check missing skills section")

    if structured_resume.get("experience"):
        plan.append("Evaluate experience relevance and impact")
    else:
        plan.append("Check missing experience section")

    plan.append("Evaluate resume structure")
    plan.append("Evaluate ATS compatibility")

    return plan


def identify_weak_area(score_breakdown):
    return min(score_breakdown, key=score_breakdown.get)


def generate_targeted_feedback(weak_area):
    feedback = []

    if weak_area == "keywords":
        feedback.append({
            "section": "Skills",
            "issue": "Important job description keywords are missing.",
            "suggestion": "Add missing JD skills naturally in Skills and Experience sections."
        })

    elif weak_area == "semantic_similarity":
        feedback.append({
            "section": "Overall Resume",
            "issue": "Resume content does not strongly align with the job description.",
            "suggestion": "Rewrite experience and project descriptions to better match the target role."
        })

    elif weak_area == "experience_relevance":
        feedback.append({
            "section": "Experience",
            "issue": "Experience section is not strongly aligned with the target role.",
            "suggestion": "Highlight role-relevant tools, responsibilities, and project outcomes."
        })

    elif weak_area == "impact":
        feedback.append({
            "section": "Experience",
            "issue": "Experience bullets lack measurable impact.",
            "suggestion": "Add metrics such as percentage improvement, time saved, cost reduced, or accuracy improved."
        })

    elif weak_area == "structure":
        feedback.append({
            "section": "Resume Structure",
            "issue": "Resume is missing important sections or has unclear structure.",
            "suggestion": "Use clear headings such as Skills, Experience, Education, and Projects."
        })

    elif weak_area == "ats":
        feedback.append({
            "section": "ATS Compatibility",
            "issue": "Resume may not be fully ATS-friendly.",
            "suggestion": "Use simple formatting, standard headings, and JD keywords."
        })

    return feedback


def reflect_on_feedback(feedback, rewrite_suggestions, rag_context):
    reflection = {
        "is_sufficient": True,
        "reflection_notes": []
    }

    if not feedback:
        reflection["is_sufficient"] = False
        reflection["reflection_notes"].append("No feedback was generated.")

    if not rag_context:
        reflection["is_sufficient"] = False
        reflection["reflection_notes"].append("No RAG context was retrieved.")

    if not rewrite_suggestions:
        reflection["reflection_notes"].append(
            "No rewrite suggestions generated because experience bullets were not found."
        )

    if reflection["is_sufficient"]:
        reflection["reflection_notes"].append(
            "Feedback is sufficient because it includes section-level issue, RAG context, rewrite guidance, and explainability."
        )

    return reflection


def generate_llm_agent_summary(agent_state, evaluation, jd_matching, weak_area, feedback):
    """
    LangChain LLM orchestration layer.

    Why:
    This adds real LLM-based reasoning on top of the existing tool pipeline.
    The LLM reviews tool outputs and explains the final decision-making.
    """

    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=0.2
        )

        prompt = f"""
You are an AI Resume Review Agent.

You are given the outputs from multiple tools:
1. Resume evaluation tool
2. Job description matching tool
3. RAG retrieval tool
4. Rewrite suggestion tool
5. Explainability tool

Explain the agent decision-making in simple professional language.

Agent Plan:
{agent_state["plan"]}

Executed Steps:
{agent_state["steps"]}

Evaluation:
{evaluation}

Job Description Matching:
{jd_matching}

Weakest Area:
{weak_area}

Feedback:
{feedback}

Return:
1. What the agent analyzed
2. Why the weak area was selected
3. What tools were used
4. Final recommendation
"""

        response = llm.invoke(prompt)
        return response.content

    except Exception as error:
        return f"LLM agent summary could not be generated: {str(error)}"


def resume_feedback_agent(resume_text, jd_text, structured_resume):
    """
    LangChain-enhanced Agentic Feedback System.

    This keeps your existing tools stable and adds an LLM reasoning layer using LangChain + Gemini.
    """

    agent_state = {
        "plan": [],
        "steps": [],
        "iterations": []
    }

    plan = decide_evaluation_plan(structured_resume)
    agent_state["plan"] = plan
    agent_state["steps"].append("Planned evaluation order: skills → experience → structure → ATS.")

    evaluation = evaluate_resume(resume_text, jd_text, structured_resume)
    agent_state["steps"].append("Called evaluation tool and generated scoring breakdown.")

    jd_matching = match_resume_with_jd(
        resume_text=resume_text,
        jd_text=jd_text,
        structured_resume=structured_resume
    )
    agent_state["steps"].append("Called JD matching tool to identify strong, partial, and missing skills.")

    weak_area = identify_weak_area(evaluation["breakdown"])
    agent_state["steps"].append(f"Identified weakest resume area: {weak_area}.")

    rag_query = f"Resume improvement best practices for {weak_area}"
    rag_context = retrieve_context(rag_query, top_k=3)
    agent_state["steps"].append("Called RAG retrieval tool and retrieved best-practice documents.")

    feedback = generate_targeted_feedback(weak_area)
    agent_state["steps"].append("Generated targeted feedback for the weakest section.")

    rewrite_suggestions = generate_rewrite_suggestions(structured_resume, jd_text)
    agent_state["steps"].append("Called rewrite tool to improve weak resume bullet points.")

    reflection = reflect_on_feedback(feedback, rewrite_suggestions, rag_context)
    agent_state["steps"].append("Performed reflection to check whether feedback is sufficient.")

    agent_state["iterations"].append({
        "iteration": 1,
        "weak_area": weak_area,
        "feedback": feedback,
        "reflection": reflection
    })

    if not reflection["is_sufficient"]:
        second_rag_query = "General resume improvement guidelines for missing sections and ATS compatibility"
        second_rag_context = retrieve_context(second_rag_query, top_k=2)

        rag_context.extend(second_rag_context)

        feedback.append({
            "section": "Overall Resume",
            "issue": "Initial feedback was not sufficient.",
            "suggestion": "Add missing resume sections and improve content using retrieved resume guidelines."
        })

        second_reflection = reflect_on_feedback(feedback, rewrite_suggestions, rag_context)

        agent_state["iterations"].append({
            "iteration": 2,
            "weak_area": "overall_resume",
            "feedback": feedback,
            "reflection": second_reflection
        })

        agent_state["steps"].append("Repeated feedback generation after reflection.")

    explainability = generate_explainability_report(
        feedback_items=feedback,
        rag_context=rag_context,
        weak_area=weak_area
    )

    agent_state["steps"].append("Generated explainability report linking feedback to sources.")

    llm_agent_summary = generate_llm_agent_summary(
        agent_state=agent_state,
        evaluation=evaluation,
        jd_matching=jd_matching,
        weak_area=weak_area,
        feedback=feedback
    )

    agent_state["steps"].append("Used LangChain + Gemini to generate final agent reasoning summary.")

    return {
        "agent_state": agent_state,
        "evaluation": evaluation,
        "job_description_matching": jd_matching,
        "weak_area": weak_area,
        "retrieved_context": rag_context,
        "feedback": feedback,
        "rewrite_suggestions": rewrite_suggestions,
        "explainability": explainability,
        "llm_agent_summary": llm_agent_summary
    }