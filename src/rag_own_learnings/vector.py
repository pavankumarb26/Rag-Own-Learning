from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


from ingestion import load_pdf
from chunking import split_documents

emdeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-miniLM-L6-v2"
)

documents = load_pdf("src/rag_own_learnings/data/sample.pdf")

chunks = split_documents(documents)

vector_store = FAISS.from_documents(
    documents=chunks,
    embedding=emdeddings
)

vector_store.save_local("faiss_index")

print("FAISS vector store created successfully!")
print("Total chunks stored:", len(chunks))


query="what was discussed in this document?"

results = vector_store.similarity_search(query,k=3)

for i, result in enumerate(results):
    print(f"\nResult {i+1}")
    print(result.page_content)
    print(result.metadata)