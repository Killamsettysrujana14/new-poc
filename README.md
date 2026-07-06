# AI Resume Reviewer

# AI Resume Reviewer & Feedback Agent

## Problem Statement

This project is an AI-powered Resume Reviewer POC that analyzes a resume against a job description and generates structured, explainable feedback using RAG and agentic reasoning.

## Features

- Accepts PDF, DOCX, and TXT resumes
- Parses resume into structured JSON
- Compares resume with job description
- Performs keyword matching
- Performs semantic similarity scoring
- Detects impact-driven bullet points
- Checks resume structure and ATS compatibility
- Uses RAG with ChromaDB
- Provides agent reasoning steps
- Generates rewrite suggestions
- Shows explainability with retrieved sources

## Tech Stack

- Python
- Streamlit
- PyMuPDF
- python-docx
- ChromaDB
- Sentence Transformers
- scikit-learn

## Architecture

Resume + Job Description
→ Resume Parser
→ Structured Resume JSON
→ JD Matcher
→ Evaluation Engine
→ RAG Retrieval
→ Agentic Feedback System
→ Explainable Output

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py