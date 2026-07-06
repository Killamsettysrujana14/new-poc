import chromadb
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "resume_knowledge_base"

embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


def chunk_text(text, chunk_size=500, overlap=100):
    """
    Splits documents into overlapping word chunks.
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start = end - overlap

    return chunks


def load_knowledge_documents():
    """
    Loads knowledge from separate files:
    1. Resume writing best practices
    2. ATS optimization guidelines
    3. Industry-specific hiring expectations
    """
    knowledge_files = [
        {
            "file_path": "data/resume_best_practices.txt",
            "source": "resume_best_practices.txt",
            "category": "resume_writing"
        },
        {
            "file_path": "data/ats_guidelines.txt",
            "source": "ats_guidelines.txt",
            "category": "ats"
        },
        {
            "file_path": "data/industry_expectations.txt",
            "source": "industry_expectations.txt",
            "category": "industry_expectations"
        }
    ]

    documents = []

    for item in knowledge_files:
        with open(item["file_path"], "r", encoding="utf-8") as file:
            documents.append({
                "source": item["source"],
                "category": item["category"],
                "content": file.read()
            })

    return documents


def build_knowledge_base():
    """
    Builds vector database.

    Flow:
    knowledge files → chunks → embeddings → ChromaDB
    """
    documents = load_knowledge_documents()

    for document_index, document in enumerate(documents):
        chunks = chunk_text(document["content"])

        for chunk_index, chunk in enumerate(chunks):
            chunk_id = f"{document['source']}_{document_index}_{chunk_index}"

            embedding = embedding_model.encode(chunk).tolist()

            collection.upsert(
                ids=[chunk_id],
                documents=[chunk],
                embeddings=[embedding],
                metadatas=[{
                    "source": document["source"],
                    "category": document["category"],
                    "chunk_index": chunk_index
                }]
            )


def retrieve_context(query, top_k=3):
    """
    Retrieval pipeline:
    Query → Embed → Top-k cosine similarity search → Context retrieval
    """
    query_embedding = embedding_model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    retrieved_context = []

    if not results["documents"]:
        return retrieved_context

    for doc, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved_context.append({
            "content": doc,
            "metadata": metadata,
            "similarity_score": round(1 - distance, 4)
        })

    return retrieved_context


def build_grounded_prompt(user_query, retrieved_context):
    """
    Creates grounded prompt using retrieved RAG context.
    """
    context_text = ""

    for index, item in enumerate(retrieved_context, start=1):
        context_text += f"""
Source {index}
Category: {item['metadata']['category']}
Source Name: {item['metadata']['source']}
Similarity Score: {item['similarity_score']}
Content:
{item['content']}
"""

    prompt = f"""
You are an AI Resume Reviewer.

Use only the retrieved context below.
Do not invent unsupported claims.
If the context is not enough, clearly say more information is needed.

Retrieved Context:
{context_text}

User Query:
{user_query}

Return:
1. Specific feedback
2. Reason for the feedback
3. Source category used
"""

    return prompt