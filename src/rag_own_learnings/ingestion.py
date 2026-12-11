from langchain_community.document_loaders import PyPDFLoader


def load_pdf(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    return documents

if __name__ == "__main__":
    file_path = "src/rag_own_learnings/data/sample.pdf"
    documents = load_pdf(file_path)
    print("Total pages:",len(documents))
    print("First page content:",documents[0].page_content)
    print("First page metadata:",documents[0].metadata )

