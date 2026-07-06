import re
import fitz
import docx


SECTION_ALIASES = {
    "summary": ["summary", "profile", "objective", "career objective", "professional summary"],
    "skills": [
        "skills", "technical skills", "core skills", "key skills",
        "programming languages", "databases", "version control system",
        "frontend", "web technologies", "methodologies"
    ],
    "experience": ["experience", "work experience", "professional experience", "internship", "internships"],
    "education": ["education", "academic details", "educational background", "qualification"],
    "projects": ["projects", "academic projects", "personal projects"],
    "certifications": ["certifications", "certification", "certificates", "courses"],
}


SKILL_CATEGORY_HEADINGS = {
    "programming languages",
    "technical skills",
    "core skills",
    "skills",
    "databases",
    "version control system",
    "frontend",
    "web technologies",
    "methodologies",
}


def extract_text_from_pdf(uploaded_file):
    text = ""
    pdf = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    for page in pdf:
        text += page.get_text("text") + "\n"
    return text


def extract_text_from_docx(uploaded_file):
    document = docx.Document(uploaded_file)
    return "\n".join(p.text for p in document.paragraphs if p.text.strip())


def extract_text_from_txt(uploaded_file):
    return uploaded_file.read().decode("utf-8", errors="ignore")


def clean_text(text):
    text = re.sub(r"\t+", " ", text)
    text = re.sub(r" +", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def normalize_line(line):
    return line.strip("•-*–| ").strip()


def detect_section(line):
    cleaned = line.lower().replace(":", "").strip()
    for section, aliases in SECTION_ALIASES.items():
        if cleaned in aliases:
            return section
    return None


def is_skill_heading(line):
    return line.lower().replace(":", "").strip() in SKILL_CATEGORY_HEADINGS


def split_skill_line(line):
    cleaned = re.sub(
        r"^(programming languages|technical skills|core skills|skills|databases|version control system|frontend|web technologies|methodologies)\s*:?",
        "",
        line,
        flags=re.IGNORECASE,
    ).strip()

    parts = re.split(r",|\||/|;", cleaned)

    skills = []
    for part in parts:
        skill = part.strip()
        if not skill:
            continue

        if len(skill.split()) > 5:
            continue

        skills.append(normalize_skill_name(skill))

    return skills


def normalize_skill_name(skill):
    mapping = {
        "python": "Python",
        "c": "C",
        "java": "Java",
        "javascript": "JavaScript",
        "html": "HTML",
        "css": "CSS",
        "sql": "SQL",
        "git": "Git",
        "gen ai": "Gen AI",
        "rag": "RAG",
        "dsa": "DSA",
        "oops": "OOPS",
        "dbms": "DBMS",
        "faiss": "FAISS",
        "llms": "LLMs",
        "llm": "LLM",
        "chromadb": "ChromaDB",
        "langchain": "LangChain",
        "streamlit": "Streamlit",
        "yolov8n": "YOLOv8n",
        "efficientdet": "EfficientDet",
    }

    cleaned = skill.strip()
    return mapping.get(cleaned.lower(), cleaned.title())


def extract_duration(line):
    patterns = [
        r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{4}\s*[-–]\s*(?:present|current|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{4})\b",
        r"\b(19|20)\d{2}\s*[-–]\s*((19|20)\d{2}|present|current)\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, line, re.IGNORECASE)
        if match:
            return match.group(0)

    return ""


def is_duration_line(line):
    return bool(extract_duration(line)) and len(line.split()) <= 6


def looks_like_education(line):
    lower = line.lower()

    education_words = [
        "b.tech", "bachelor", "master", "degree", "engineering",
        "intermediate", "secondary education", "college", "school",
        "university", "cgpa"
    ]

    return any(word in lower for word in education_words) or is_duration_line(line)


def looks_like_project_title(line):
    if len(line.split()) > 9:
        return False

    lower = line.lower()

    project_words = [
        "chatbot", "system", "application", "assistant", "detection",
        "recommendation", "question answering", "automation", "classifier",
        "portal", "website", "quiz", "dashboard"
    ]

    return any(word in lower for word in project_words)


def looks_like_experience_header(line):
    lower = line.lower()

    if looks_like_certification(line):
        return False

    role_words = [
        "intern", "developer", "engineer", "analyst",
        "associate", "consultant", "trainee"
    ]

    return any(word in lower for word in role_words)


def looks_like_certification(line):
    lower = line.lower()

    cert_words = [
        "certification", "certificate", "certified", "coursera",
        "udemy", "academy", "excler", "cisco"
    ]

    return any(word in lower for word in cert_words)


def parse_experience_header(line):
    cleaned = line.strip("[] ")
    duration = extract_duration(cleaned)

    if duration:
        cleaned = cleaned.replace(duration, "").strip(" ,-–|()")

    role = cleaned
    company = ""

    if " at " in cleaned.lower():
        parts = re.split(r"\s+at\s+", cleaned, flags=re.IGNORECASE)
        role = parts[0].strip("[] ")
        company = parts[1].strip("[] ") if len(parts) > 1 else ""

    elif "," in cleaned:
        parts = [p.strip("[] ") for p in cleaned.split(",", 1)]

        first_is_role = looks_like_experience_header(parts[0])
        second_is_role = len(parts) > 1 and looks_like_experience_header(parts[1])

        if first_is_role:
            role = parts[0]
            company = parts[1] if len(parts) > 1 else ""
        elif second_is_role:
            company = parts[0]
            role = parts[1]
        else:
            role = parts[0]
            company = parts[1] if len(parts) > 1 else ""

    elif "|" in cleaned:
        parts = [p.strip("[] ") for p in cleaned.split("|", 1)]
        role = parts[0]
        company = parts[1] if len(parts) > 1 else ""

    elif " - " in cleaned:
        parts = [p.strip("[] ") for p in cleaned.split(" - ", 1)]
        role = parts[0]
        company = parts[1] if len(parts) > 1 else ""

    return {
        "role": role,
        "company": company,
        "duration": duration,
        "bullets": []
    }


def create_project(title):
    return {
        "title": title,
        "description": "",
        "technologies": []
    }


def parse_education_lines(lines):
    education = []
    buffer = []

    for line in lines:
        buffer.append(line)

    if buffer:
        education.append({
            "details": " ".join(buffer),
            "duration": extract_duration(" ".join(buffer)),
            "cgpa": extract_cgpa(" ".join(buffer))
        })

    return education


def extract_cgpa(text):
    match = re.search(r"cgpa\s*[:|]?\s*([0-9.]+)", text, re.IGNORECASE)
    return match.group(1) if match else ""


def finalize_project(project):
    if project:
        project["description"] = project["description"].strip()
    return project


def parse_resume_text(text):
    text = clean_text(text)
    lines = [normalize_line(line) for line in text.split("\n") if normalize_line(line)]

    data = {
        "name": "",
        "summary": "",
        "skills": [],
        "experience": [],
        "education": [],
        "projects": [],
        "certifications": [],
        "missing_sections": []
    }

    if not lines:
        data["missing_sections"] = ["skills", "experience", "education"]
        return data

    data["name"] = lines[0]

    current_section = None
    current_experience = None
    current_project = None
    education_lines = []

    for line in lines[1:]:
        lower = line.lower()

        detected = detect_section(line)

        if detected:
            current_section = detected
            current_experience = None

            if current_project:
                finalize_project(current_project)
                current_project = None

            continue

        # Skill sub-headings like Programming Languages, Databases, Frontend
        if is_skill_heading(line):
            current_section = "skills"
            continue

        # Auto-detect education even if heading is missing
        if looks_like_education(line):
            current_section = "education"
            current_experience = None

            if current_project:
                finalize_project(current_project)
                current_project = None

            education_lines.append(line)
            continue

        # Auto-detect project titles even if heading is missing
        if looks_like_project_title(line):
            current_section = "projects"
            current_project = create_project(line)
            data["projects"].append(current_project)
            continue

        # Auto-detect experience headers even if heading is missing
        if looks_like_experience_header(line):
            current_section = "experience"
            current_project = None
            current_experience = parse_experience_header(line)
            data["experience"].append(current_experience)
            continue

        # Auto-detect certifications
        if looks_like_certification(line):
            current_section = "certifications"
            data["certifications"].append(line)
            continue

        # Section-specific processing
        if current_section == "summary":
            data["summary"] += line + " "

        elif current_section == "skills":
            data["skills"].extend(split_skill_line(line))

        elif current_section == "education":
            education_lines.append(line)

        elif current_section == "projects":
            if current_project:
                current_project["description"] += " " + line
                current_project["technologies"].extend(split_skill_line(line))

        elif current_section == "experience":
            if current_experience:
                if is_duration_line(line):
                    current_experience["duration"] = extract_duration(line)
                else:
                    if current_experience["bullets"] and (
                        line.lower().startswith("and ")
                        or len(line.split()) <= 3
                    ):
                        current_experience["bullets"][-1] += " " + line
                    else:
                        current_experience["bullets"].append(line)

        elif current_section == "certifications":
            data["certifications"].append(line)

        else:
            # If summary heading is missing, first paragraph after name/contact is usually summary.
            if len(line.split()) > 8 and not data["summary"]:
                data["summary"] += line + " "

    data["summary"] = data["summary"].strip()

    data["skills"] = sorted(set(
        skill for skill in data["skills"]
        if skill and len(skill.split()) <= 5
    ))

    if education_lines:
        data["education"] = parse_education_lines(education_lines)

    for project in data["projects"]:
        project["description"] = project["description"].strip()
        project["technologies"] = sorted(set(project["technologies"]))

    data["certifications"] = sorted(set(data["certifications"]))

    for section in ["skills", "experience", "education"]:
        if not data[section]:
            data["missing_sections"].append(section)

    return data


def parse_resume(uploaded_file, file_type):
    try:
        if file_type == "pdf":
            text = extract_text_from_pdf(uploaded_file)
        elif file_type == "docx":
            text = extract_text_from_docx(uploaded_file)
        elif file_type == "txt":
            text = extract_text_from_txt(uploaded_file)
        else:
            raise ValueError("Unsupported file format. Please upload PDF, DOCX, or TXT.")

        return {
            "raw_text": text,
            "structured_data": parse_resume_text(text),
            "status": "success"
        }

    except Exception as error:
        return {
            "raw_text": "",
            "structured_data": {
                "name": "",
                "summary": "",
                "skills": [],
                "experience": [],
                "education": [],
                "projects": [],
                "certifications": [],
                "missing_sections": ["skills", "experience", "education"]
            },
            "status": "failed",
            "error": str(error)
        }