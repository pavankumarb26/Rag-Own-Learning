from langchain_community.document_loaders import PyPDFLoader


if __name__ == "__main__":
    file_path = "src/rag_own_learnings/data/sample.pdf"
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    print("Total pages:",len(documents))
    print("First page content:",documents[0].page_content)
    print("First page metadata:",documents[0].metadata )

