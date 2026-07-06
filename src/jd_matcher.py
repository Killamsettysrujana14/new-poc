import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


model = SentenceTransformer("all-MiniLM-L6-v2")


JD_SKILL_SECTION_HEADINGS = [
    "required skills",
    "preferred skills",
    "technical skills",
    "key skills",
    "skills",
    "must have",
    "must-have skills",
    "nice to have",
    "good to have",
    "requirements",
    "qualifications",
    "required qualifications",
    "preferred qualifications",
    "skills required"
]


JD_STOP_SECTION_HEADINGS = [
    "responsibilities",
    "roles and responsibilities",
    "about the role",
    "about us",
    "job description",
    "education",
    "benefits",
    "location",
    "experience",
    "what we offer",
    "company overview"
]


REMOVE_PREFIXES = [
    "strong knowledge of",
    "experience with",
    "experience in",
    "knowledge of",
    "familiarity with",
    "hands-on experience in",
    "hands on experience in",
    "good understanding of",
    "working knowledge of",
    "proficiency in",
    "proficient in",
    "must have",
    "nice to have"
]


def normalize_text(text):
    """
    Cleans text for comparison.
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9+#./&() -]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_skill_name(skill):
    """
    Generic skill name normalizer.
    No technology list is hardcoded here.
    """
    skill = skill.strip()
    skill = re.sub(r"\(.*?\)", "", skill).strip()
    skill = re.sub(r"\s+", " ", skill)

    if not skill:
        return ""

    words = []

    for word in skill.split():
        if word.isupper():
            words.append(word)
        elif len(word) <= 3 and word.lower() not in ["and", "or", "the"]:
            words.append(word.upper())
        else:
            words.append(word.capitalize())

    return " ".join(words)


def is_heading(line, heading_list):
    """
    Checks if a line is a section heading.
    """
    cleaned = normalize_text(line)
    return cleaned in heading_list


def remove_prefix_phrases(text):
    """
    Removes non-skill starter phrases.
    """
    cleaned = text.strip()

    for prefix in REMOVE_PREFIXES:
        pattern = rf"^{re.escape(prefix)}\s+"
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)

    return cleaned.strip()


def clean_skill_candidate(candidate):
    """
    Cleans one extracted skill candidate.
    """
    candidate = candidate.strip("•-*–|:,. ")
    candidate = remove_prefix_phrases(candidate)

    candidate = re.sub(
        r"\b(preferred|required|mandatory|optional)\b",
        "",
        candidate,
        flags=re.IGNORECASE
    ).strip()

    candidate = re.sub(r"\s+", " ", candidate)

    return candidate


def is_valid_skill_candidate(candidate):
    """
    Filters invalid lines that are probably not skills.
    """
    if not candidate:
        return False

    words = candidate.split()

    if len(words) > 6:
        return False

    invalid_phrases = [
        "we are looking",
        "you will",
        "candidate should",
        "bachelor",
        "degree",
        "location",
        "experience",
        "responsibilities",
        "about the role",
        "job description"
    ]

    lower = candidate.lower()

    if any(phrase in lower for phrase in invalid_phrases):
        return False

    if len(candidate) <= 1:
        return False

    return True
def split_skill_candidates(text):
    """
    Splits a skill line into possible skill names.

    Example:
    "Python, FastAPI, Docker / Kubernetes"
    becomes:
    ["Python", "FastAPI", "Docker", "Kubernetes"]
    """
    text = text.replace(" and ", ", ")
    text = text.replace(" or ", ", ")

    candidates = re.split(r",|\||/|;|•|\n", text)

    cleaned_candidates = []

    for candidate in candidates:
        candidate = clean_skill_candidate(candidate)

        if is_valid_skill_candidate(candidate):
            cleaned_candidates.append(normalize_skill_name(candidate))

    return cleaned_candidates


def extract_jd_skills(jd_text):
    """
    Dynamically extracts skills from the Job Description.

    This does NOT use a hardcoded technology list.

    Logic:
    1. Start collecting when a skills-related heading appears.
    2. Stop collecting when a non-skill section heading appears.
    3. Split collected lines into skills.
    """
    lines = [
        line.strip()
        for line in jd_text.split("\n")
        if line.strip()
    ]

    collecting_skills = False
    extracted_skills = []

    for line in lines:
        normalized_line = normalize_text(line)

        if is_heading(normalized_line, JD_SKILL_SECTION_HEADINGS):
            collecting_skills = True
            continue

        if is_heading(normalized_line, JD_STOP_SECTION_HEADINGS):
            collecting_skills = False
            continue

        if collecting_skills:
            extracted_skills.extend(split_skill_candidates(line))

    return sorted(set(extracted_skills))


def extract_resume_skills(resume_text, structured_resume=None):
    """
    Extracts resume skills.

    Priority:
    1. Use structured_resume['skills'] from parser if available.
    2. Fallback: extract from raw resume text skill section.
    """
    if structured_resume and structured_resume.get("skills"):
        skills = structured_resume["skills"]

        cleaned_skills = []

        for skill in skills:
            if isinstance(skill, dict):
                skill_name = skill.get("name", "")
            else:
                skill_name = str(skill)

            skill_name = clean_skill_candidate(skill_name)

            if is_valid_skill_candidate(skill_name):
                cleaned_skills.append(normalize_skill_name(skill_name))

        return sorted(set(cleaned_skills))

    # fallback when structured resume is not passed
    return extract_jd_skills(resume_text)


def calculate_skill_similarity(skill_a, skill_b):
    """
    Calculates semantic similarity between two skill names.
    This helps match:
    "ML" with "Machine Learning"
    "CI CD" with "CI/CD"
    "REST API" with "REST APIs"
    """
    embeddings = model.encode([skill_a, skill_b])

    similarity = cosine_similarity(
        [embeddings[0]],
        [embeddings[1]]
    )[0][0]

    return round(float(similarity), 4)


def build_similarity_matrix(resume_skills, jd_skills):
    """
    Builds similarity matrix between every resume skill and every JD skill.
    """
    matrix = []

    for jd_skill in jd_skills:
        row = {
            "jd_skill": jd_skill,
            "comparisons": []
        }

        for resume_skill in resume_skills:
            similarity = calculate_skill_similarity(resume_skill, jd_skill)

            row["comparisons"].append({
                "resume_skill": resume_skill,
                "similarity": similarity
            })

        matrix.append(row)

    return matrix


def find_best_match(jd_skill, resume_skills):
    """
    Finds the best resume skill match for a JD skill.
    """
    best_match = None
    best_score = 0

    for resume_skill in resume_skills:
        jd_lower = jd_skill.lower()
        resume_lower = resume_skill.lower()

        # Exact normalized match
        if jd_lower == resume_lower:
            return {
                "resume_skill": resume_skill,
                "score": 1.0,
                "match_type": "strong"
            }

        # One contains another, example: REST API vs REST APIs
        

        similarity = calculate_skill_similarity(resume_skill, jd_skill)

        if similarity > best_score:
            best_score = similarity
            best_match = resume_skill

    if best_match is None:
        return {
            "resume_skill": None,
            "score": 0,
            "match_type": "missing"
        }

    if best_score >= 0.90:
        match_type = "strong"
    elif best_score >= 0.75:
        match_type = "partial"
    else:
        match_type = "missing"

    return {
        "resume_skill": best_match,
        "score": round(best_score, 4),
        "match_type": match_type
    }
def compare_skills(resume_text, jd_text, structured_resume=None):
    """
    Compares resume skills with JD skills.

    Output:
    - strong matches
    - partial matches
    - missing skills
    - keyword match percentage
    """
    resume_skills = extract_resume_skills(
        resume_text=resume_text,
        structured_resume=structured_resume
    )

    jd_skills = extract_jd_skills(jd_text)

    strong_matches = []
    partially_matched = []
    missing_skills = []

    match_details = []

    for jd_skill in jd_skills:
        match_result = find_best_match(jd_skill, resume_skills)

        detail = {
            "jd_skill": jd_skill,
            "matched_resume_skill": match_result["resume_skill"],
            "similarity_score": match_result["score"],
            "match_type": match_result["match_type"]
        }

        match_details.append(detail)

        if match_result["match_type"] == "strong":
            strong_matches.append(jd_skill)

        elif match_result["match_type"] == "partial":
            partially_matched.append(jd_skill)

        else:
            missing_skills.append(jd_skill)

    keyword_match_percentage = 0

    if jd_skills:
        keyword_match_percentage = round(
            ((len(strong_matches) + 0.5 * len(partially_matched)) / len(jd_skills)) * 100,
            2
        )

    return {
        "resume_skills": resume_skills,
        "jd_required_skills": jd_skills,
        "strong_matches": sorted(set(strong_matches)),
        "partially_matched": sorted(set(partially_matched)),
        "missing_skills": sorted(set(missing_skills)),
        "keyword_match_percentage": keyword_match_percentage,
        
    }


def embedding_similarity(resume_text, jd_text):
    """
    Performs full resume-to-JD semantic similarity.
    This checks overall meaning-level alignment.
    """
    embeddings = model.encode([resume_text, jd_text])

    similarity = cosine_similarity(
        [embeddings[0]],
        [embeddings[1]]
    )[0][0]

    return round(float(similarity) * 100, 2)


def match_resume_with_jd(resume_text, jd_text, structured_resume=None):
    """
    Main JD matching function.

    Works with:
    - dynamic JD skill extraction
    - parser-provided resume skills
    - embedding-based partial matching
    - semantic similarity
    """
    skill_match_result = compare_skills(
        resume_text=resume_text,
        jd_text=jd_text,
        structured_resume=structured_resume
    )

    semantic_score = embedding_similarity(resume_text, jd_text)

    return {
        "skill_matching": skill_match_result,
        "semantic_similarity_score": semantic_score
    }
