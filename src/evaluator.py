import re
from src.jd_matcher import compare_skills, embedding_similarity


ACTION_VERBS = [
    "developed", "implemented", "created", "designed",
    "optimized", "automated", "improved", "reduced",
    "increased", "built", "managed", "delivered",
    "led", "integrated", "deployed", "analyzed"
]


ROLE_KEYWORDS = [
    "developer", "engineer", "analyst", "intern",
    "machine learning", "ai", "backend", "frontend",
    "data", "software", "api", "cloud"
]


def calculate_keyword_score(resume_text, jd_text):
    """
    Calculates keyword overlap score between resume and JD.
    """
    result = compare_skills(resume_text, jd_text)
    return result["keyword_match_percentage"]


def calculate_semantic_score(resume_text, jd_text):
    """
    Calculates meaning-level similarity using embeddings.
    """
    return embedding_similarity(resume_text, jd_text)


def calculate_experience_relevance(resume_text, jd_text):
    """
    Checks whether resume experience aligns with role expectations in JD.
    """
    resume_lower = resume_text.lower()
    jd_lower = jd_text.lower()

    matched_roles = 0
    total_role_keywords = 0

    for keyword in ROLE_KEYWORDS:
        if keyword in jd_lower:
            total_role_keywords += 1
            if keyword in resume_lower:
                matched_roles += 1

    if total_role_keywords == 0:
        return 50

    return round((matched_roles / total_role_keywords) * 100, 2)


def calculate_impact_score(resume_text):
    """
    Detects action verbs and measurable metrics.
    """
    text = resume_text.lower()

    metrics = re.findall(r"\d+%|\d+\+|\$\d+|\d+ years|\d+ months|\d+x", text)
    action_count = sum(1 for verb in ACTION_VERBS if verb in text)

    score = min(100, len(metrics) * 15 + action_count * 8)

    return round(score, 2)


def calculate_structure_score(structured_resume):
    """
    Checks important resume sections.
    """
    score = 0

    if structured_resume.get("name"):
        score += 10

    if structured_resume.get("skills"):
        score += 25

    if structured_resume.get("experience"):
        score += 30

    if structured_resume.get("education"):
        score += 20

    if structured_resume.get("projects"):
        score += 15

    return min(score, 100)


def calculate_ats_score(resume_text):
    """
    Checks basic ATS compatibility.
    """
    text = resume_text.lower()

    score = 0

    standard_sections = ["skills", "experience", "education"]

    for section in standard_sections:
        if section in text:
            score += 20

    if len(resume_text.split()) >= 150:
        score += 20

    noisy_symbols = len(re.findall(r"[^\w\s.,:/()\-+%]", resume_text))

    if noisy_symbols < 30:
        score += 20

    return min(score, 100)


def evaluate_resume(resume_text, jd_text, structured_resume):
    """
    Final Resume Evaluation Engine.

    Scoring weights:
    - Keywords: 20%
    - Semantic similarity: 20%
    - Experience relevance: 20%
    - Impact: 15%
    - Structure: 15%
    - ATS: 10%
    """
    keyword_score = calculate_keyword_score(resume_text, jd_text)
    semantic_score = calculate_semantic_score(resume_text, jd_text)
    experience_score = calculate_experience_relevance(resume_text, jd_text)
    impact_score = calculate_impact_score(resume_text)
    structure_score = calculate_structure_score(structured_resume)
    ats_score = calculate_ats_score(resume_text)

    final_score = round(
        keyword_score * 0.20 +
        semantic_score * 0.20 +
        experience_score * 0.20 +
        impact_score * 0.15 +
        structure_score * 0.15 +
        ats_score * 0.10,
        2
    )

    return {
        "score": final_score,
        "breakdown": {
            "keywords": keyword_score,
            "semantic_similarity": semantic_score,
            "experience_relevance": experience_score,
            "impact": impact_score,
            "structure": structure_score,
            "ats": ats_score
        }
    }