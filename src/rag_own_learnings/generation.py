import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

faiss_vectors = FAISS.load_local(
    "faiss_index",
    HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ),
    allow_dangerous_deserialization=True
)

question = "What was discussed in this document?"
results = faiss_vectors.similarity_search(question, k=3)

context = ""

for result in results:
    context += result.page_content + "\n\n"

prompt = f"""
Answer the question using only the context below.

Context:
{context}

Question:
{question}

If the answer is not available in the context, say
"I don't know based on the provided document."
"""

response = llm.invoke(prompt)

print(response.content)