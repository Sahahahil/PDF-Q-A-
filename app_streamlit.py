import os
import streamlit as st
from rag_pdf_qa import (
    DATA_FOLDER,
    build_chain,
    build_retriever,
    load_documents,
    split_documents,
)

def format_source(doc):
    source = os.path.basename(doc.metadata.get("source", "unknown"))
    page = doc.metadata.get("page")
    if page is None:
        return source
    return f"{source} • page {page}"

@st.cache_data(show_spinner="Loading and chunking PDFs...")
def load_and_chunk(data_folder: str):
    docs = load_documents(data_folder)
    if not docs:
        return [], []

    chunks = split_documents(docs)
    return docs, chunks


@st.cache_resource(show_spinner="Building vector store...")
def make_retriever(chunks):
    return build_retriever(chunks)


@st.cache_resource(show_spinner="Preparing QA chain...")
def make_chain(_retriever):
    return build_chain(_retriever)


def main():
    st.set_page_config(page_title="PDF Q&A RAG", page_icon="📄", layout="wide")
    st.title("PDF Q&A RAG")
    st.caption("Ask questions across all PDFs stored in the data/ folder.")

    docs, chunks = load_and_chunk(DATA_FOLDER)
    if not chunks:
        st.warning("No PDFs found in data/. Add files and refresh the app.")
        return

    retriever = make_retriever(chunks)
    qa_chain = make_chain(_retriever=retriever)

    if "history" not in st.session_state:
        st.session_state.history = []

    for entry in st.session_state.history:
        with st.chat_message(entry["role"]):
            st.markdown(entry["content"])
            if entry.get("sources"):
                with st.expander("Sources"):
                    for doc in entry["sources"]:
                        st.markdown(f"- {format_source(doc)}")

    user_input = st.chat_input("Ask a question about your PDFs")
    if not user_input:
        return

    st.chat_message("user").markdown(user_input)

    with st.spinner("Thinking..."):
        docs_used = retriever.invoke(user_input)
        answer = qa_chain.invoke(user_input)

    st.session_state.history.append({"role": "user", "content": user_input})
    st.session_state.history.append({"role": "assistant", "content": answer, "sources": docs_used})

    with st.chat_message("assistant"):
        st.markdown(answer)
        with st.expander("Sources"):
            for doc in docs_used:
                st.markdown(f"- {format_source(doc)}")

if __name__ == "__main__":
    main()
