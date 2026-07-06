def format_sources(rag_context):
    """
    Converts retrieved RAG documents into clean source format.

    Why:
    The explainability layer must show which documents were used
    to generate feedback.
    """
    sources = []

    for item in rag_context:
        sources.append({
            "source": item["metadata"].get("source", "unknown"),
            "category": item["metadata"].get("category", "unknown"),
            "content": item["content"],
            "similarity_score": item.get("similarity_score", None)
        })

    return sources


def build_explanation(section, issue, suggestion, reason, rag_context):
    """
    Builds one explainable feedback item.

    Why:
    Every suggestion should clearly show:
    - Which resume section has the issue
    - What the issue is
    - What suggestion is given
    - Why the suggestion is given
    - Which RAG sources support it
    """
    return {
        "resume_section": section,
        "issue": issue,
        "suggestion": suggestion,
        "reason": reason,
        "retrieved_sources_used": format_sources(rag_context)
    }


def generate_explainability_report(feedback_items, rag_context, weak_area):
    """
    Creates explainability report for all feedback suggestions.

    This links feedback to:
    - Resume section
    - Reasoning
    - Retrieved RAG documents
    """
    explanations = []

    for feedback in feedback_items:
        section = feedback.get("section", "Overall Resume")
        issue = feedback.get("issue", "Issue identified during resume evaluation.")
        suggestion = feedback.get("suggestion", "Improve this section based on best practices.")

        if weak_area == "impact":
            reason = (
                "The experience section appears to have weak measurable impact. "
                "The retrieved resume guideline recommends using action verbs and measurable outcomes."
            )

        elif weak_area == "keywords":
            reason = (
                "The resume is missing important job description keywords. "
                "The retrieved ATS guideline recommends including relevant JD keywords naturally."
            )

        elif weak_area == "ats":
            reason = (
                "The resume may not be fully ATS-friendly. "
                "The retrieved ATS guideline recommends simple formatting and standard section headings."
            )

        elif weak_area == "structure":
            reason = (
                "The resume structure is incomplete or unclear. "
                "The retrieved resume guideline recommends clear sections like Skills, Experience, Education, and Projects."
            )

        else:
            reason = (
                "The resume can be improved for better role alignment. "
                "The retrieved industry guideline recommends matching experience with target role expectations."
            )

        explanations.append(
            build_explanation(
                section=section,
                issue=issue,
                suggestion=suggestion,
                reason=reason,
                rag_context=rag_context
            )
        )

    return explanations