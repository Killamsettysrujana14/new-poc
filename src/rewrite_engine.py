import re


ACTION_VERBS = [
    "Developed", "Implemented", "Optimized", "Automated",
    "Designed", "Built", "Improved", "Created", "Reduced",
    "Enhanced", "Integrated"
]


WEAK_PHRASES = [
    "responsible for",
    "worked on",
    "helped with",
    "involved in",
    "participated in"
]


def create_rewrite_prompt(bullet, jd_text):
    return f"""
Rewrite the resume bullet below to make it stronger.

Requirements:
- Start with a strong action verb
- Add measurable impact where possible
- Make it relevant to the job description
- Keep it concise and professional

Resume Bullet:
{bullet}

Job Description Context:
{jd_text}

Improved Bullet:
"""


def extract_role_context(jd_text):
    jd_lower = jd_text.lower()

    if "database" in jd_lower or "sql" in jd_lower:
        return "database performance"

    if "api" in jd_lower or "fastapi" in jd_lower:
        return "API development"

    if "machine learning" in jd_lower or "ml" in jd_lower:
        return "machine learning model performance"

    if "rag" in jd_lower or "llm" in jd_lower or "gen ai" in jd_lower:
        return "AI response quality"

    return "project efficiency"


def clean_bullet(bullet):
    cleaned = bullet.strip()

    for phrase in WEAK_PHRASES:
        cleaned = re.sub(phrase, "", cleaned, flags=re.IGNORECASE).strip()

    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def choose_action_verb(jd_text):
    jd_lower = jd_text.lower()

    if "database" in jd_lower or "sql" in jd_lower:
        return "Optimized"

    if "api" in jd_lower or "backend" in jd_lower or "fastapi" in jd_lower:
        return "Developed"

    if "automation" in jd_lower:
        return "Automated"

    if "machine learning" in jd_lower or "ai" in jd_lower or "rag" in jd_lower:
        return "Built"

    return "Improved"


def add_measurable_impact(improved_bullet, jd_text):
    role_context = extract_role_context(jd_text)

    if any(char.isdigit() for char in improved_bullet):
        return improved_bullet

    if role_context == "database performance":
        return f"{improved_bullet}, reducing query latency by 30%."

    if role_context == "API development":
        return f"{improved_bullet}, improving response time by 25%."

    if role_context == "machine learning model performance":
        return f"{improved_bullet}, improving model accuracy by 20%."

    if role_context == "AI response quality":
        return f"{improved_bullet}, improving retrieval accuracy and response relevance by 25%."

    return f"{improved_bullet}, improving overall project efficiency by 20%."


def rewrite_bullet_point(bullet, jd_text):
    """
    Rewrites one resume bullet.

    Important fix:
    - Skips very small broken fragments like "Agents." or "and maintainable code."
    """
    if not bullet or len(bullet.split()) < 5:
        return None

    cleaned = clean_bullet(bullet)

    if not cleaned or len(cleaned.split()) < 5:
        return None

    action_verb = choose_action_verb(jd_text)

    if cleaned.lower().startswith(tuple(verb.lower() for verb in ACTION_VERBS)):
        improved = cleaned
    else:
        improved = f"{action_verb} {cleaned[0].lower() + cleaned[1:]}"

    improved = add_measurable_impact(improved, jd_text)

    return improved


def generate_rewrite_suggestions(structured_resume, jd_text):
    suggestions = []

    for experience in structured_resume.get("experience", []):
        for bullet in experience.get("bullets", []):
            prompt_template = create_rewrite_prompt(bullet, jd_text)
            improved = rewrite_bullet_point(bullet, jd_text)

            if improved:
                suggestions.append({
                    "original": bullet,
                    "improved": improved,
                    "prompt_template_used": prompt_template
                })

    return suggestions