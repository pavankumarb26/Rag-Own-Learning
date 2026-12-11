from langchain_text_splitters import RecursiveCharacterTextSplitter
from ingestion import load_pdf

def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(documents)
    return chunks


if __name__ == "__main__":
    file_path = "src/rag_own_learnings/data/sample.pdf"
    documents = load_pdf(file_path)
    split_docs = split_documents(documents)
    print("Total chunks:", len(split_docs))
    print("First chunk content:", split_docs[0].page_content)   