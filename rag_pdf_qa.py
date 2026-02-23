import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import DocArrayInMemorySearch
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

DATA_FOLDER = "data"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama2"


def load_documents(data_folder: str = DATA_FOLDER):
    if not os.path.exists(data_folder):
        return []

    docs = []
    for file_name in sorted(os.listdir(data_folder)):
        if file_name.lower().endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(data_folder, file_name))
            docs.extend(loader.load())
    return docs


def split_documents(documents, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(documents)


def build_retriever(chunks, model_name: str = EMBEDDING_MODEL):
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    store = DocArrayInMemorySearch.from_documents(chunks, embedding=embeddings)
    return store.as_retriever(search_kwargs={"k": 3})


def build_chain(retriever, llm_model: str = LLM_MODEL, temperature: float = 0):
    prompt = ChatPromptTemplate.from_template(
        """
        Answer the question using ONLY the provided context.
        If the answer is not in the context, say "I don't know."

        Context:
        {context}

        Question:
        {input}
        """
    )

    llm = Ollama(model=llm_model, temperature=temperature)
    format_docs = RunnableLambda(lambda docs: "\n\n".join(doc.page_content for doc in docs))

    return {"context": retriever | format_docs, "input": RunnablePassthrough()} | prompt | llm | StrOutputParser()


def main():
    print("\nPDF Q&A RAG BOT ASSEMBLED!")
    print("Type your question or 'exit' to quit.")

    documents = load_documents()
    if not documents:
        print("No PDFs found in data/. Add files and try again.")
        return

    chunks = split_documents(documents)
    retriever = build_retriever(chunks)
    qa_chain = build_chain(retriever)

    while True:
        query = input("\nQuery: ")

        if query.lower() in ["exit", "quit"]:
            print("Have a nice day 👋")
            break

        result = qa_chain.invoke(query)

        print("\nAnswer:")
        print(result)


if __name__ == "__main__":
    main()
