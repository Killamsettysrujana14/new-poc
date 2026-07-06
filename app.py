
import streamlit as st
from src.llm_agent import langchain_resume_agent
from src.parser import parse_resume
from src.rag import build_knowledge_base
from src.agent import resume_feedback_agent


st.set_page_config(
    page_title="AI Resume Reviewer",
    page_icon="📄",
    layout="wide"
)


@st.cache_resource
def initialize_rag():
    """
    Builds the RAG knowledge base only once.
    This avoids rebuilding ChromaDB every time the app refreshes.
    """
    build_knowledge_base()


def main():
    st.title("AI Resume Reviewer & Feedback Agent")

    st.write(
        """
        This application reviews a resume against a job description using:
        resume parsing, RAG, scoring, agentic reasoning, rewrite suggestions,
        and explainability.
        """
    )

    initialize_rag()

    st.sidebar.header("Input Section")

    uploaded_file = st.sidebar.file_uploader(
        "Upload Resume",
        type=["pdf", "docx", "txt"]
    )

    job_description = st.text_area(
        "Paste Job Description",
        height=220,
        placeholder="Paste the job description here..."
    )

    if st.button("Review Resume"):
        if uploaded_file is None:
            st.error("Please upload a resume file.")
            return

        if not job_description.strip():
            st.error("Please paste a job description.")
            return

        file_type = uploaded_file.name.split(".")[-1].lower()

        with st.spinner("Parsing resume and generating feedback..."):
            parsed_resume = parse_resume(uploaded_file, file_type)
           

            if parsed_resume.get("status") == "failed":
                st.error("Resume parsing failed.")
                st.write(parsed_resume.get("error"))
                return

            resume_text = parsed_resume["raw_text"]
            structured_resume = parsed_resume["structured_data"]

            result = resume_feedback_agent(
                resume_text=resume_text,
                jd_text=job_description,
                structured_resume=structured_resume
            )
            langchain_result = langchain_resume_agent(
            resume_text=resume_text,
            jd_text=job_description,
            structured_resume=structured_resume
            )

        st.success("Resume review completed successfully.")

        st.header("1. Overall Resume Score")
        st.metric(
            label="Final Score",
            value=result["evaluation"]["score"]
        )

        st.header("2. Score Breakdown")
        st.json(result["evaluation"]["breakdown"])

        st.header("3. Parsed Resume Structure")
        st.json(structured_resume)

        st.header("4. Job Description Matching")
        st.json(result["job_description_matching"])

        st.header("5. Weakest Area Identified")
        st.warning(result["weak_area"])

        st.header("6. Agentic Reasoning Steps")
        for step in result["agent_state"]["steps"]:
            st.write("✅", step)

        st.header("7. Agent Plan")
        for plan_item in result["agent_state"]["plan"]:
            st.write("•", plan_item)

        st.header("8. Feedback")
        for item in result["feedback"]:
            st.subheader(item["section"])
            st.write("**Issue:**", item["issue"])
            st.write("**Suggestion:**", item["suggestion"])

        st.header("9. Rewrite Suggestions")
        if result["rewrite_suggestions"]:
            for suggestion in result["rewrite_suggestions"]:
                st.write("**Original Bullet:**")
                st.write(suggestion["original"])

                st.write("**Improved Bullet:**")
                st.success(suggestion["improved"])

                with st.expander("Prompt Template Used"):
                    st.code(suggestion["prompt_template_used"])

                st.divider()
        else:
            st.info("No rewrite suggestions found because experience bullets were not detected.")

        st.header("10. Retrieved RAG Context")
        for context in result["retrieved_context"]:
            st.write("**Source:**", context["metadata"].get("source"))
            st.write("**Category:**", context["metadata"].get("category"))
            st.write("**Similarity Score:**", context.get("similarity_score"))
            st.write(context["content"])
            st.divider()

       
        st.header("11. Explainability Report")
        st.json(result["explainability"])

        # NEW SECTION
        st.header("12. LangChain Agent Summary")
        st.write(langchain_result["agent_output"])

        st.header("13. Agent Iterations")
        st.json(result["agent_state"]["iterations"])
        

        

if __name__ == "__main__":
    main()
