import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()  # reads OPENAI_API_KEY from .env

PROMPT = ChatPromptTemplate.from_template(
    """Answer the question using ONLY the context below.
If the answer is not in the context, say "I couldn't find that in the document."

Context:
{context}

Question: {question}"""
)


@st.cache_resource(show_spinner="Reading and indexing your PDF...")
def build_vector_store(file_bytes: bytes):
    """PDF -> chunks -> embeddings -> FAISS index."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        path = tmp.name
    try:
        pages = PyPDFLoader(path).load()
    finally:
        os.remove(path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(pages)
    if not chunks:
        return None  # scanned or empty PDF: no text to index
    return FAISS.from_documents(chunks, OpenAIEmbeddings(model="text-embedding-3-small"))


def answer_question(vector_store, question: str):
    """Retrieve the most relevant chunks, then ask the LLM to answer from them."""
    docs = vector_store.similarity_search(question, k=4)
    context = "\n\n".join(d.page_content for d in docs)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = PROMPT | llm | StrOutputParser()
    return chain.invoke({"context": context, "question": question}), docs


st.set_page_config(page_title="AI PDF Chatbot", page_icon="💬")
st.title("💬 AI PDF Chatbot (RAG)")
st.caption("Upload a PDF and ask questions about it.")

if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is missing. Add it to your .env file and restart the app.")
    st.stop()

uploaded = st.file_uploader("Upload a PDF", type="pdf")

if "messages" not in st.session_state:
    st.session_state.messages = []

if uploaded:
    # start a fresh chat when a different PDF is uploaded
    if st.session_state.get("file_id") != uploaded.file_id:
        st.session_state.file_id = uploaded.file_id
        st.session_state.messages = []

    store = build_vector_store(uploaded.getvalue())
    if store is None:
        st.error("No text found in this PDF. Scanned image PDFs are not supported.")
        st.stop()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if question := st.chat_input("Ask a question about your PDF"):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, sources = answer_question(store, question)
            st.write(answer)
            with st.expander("Sources"):
                for d in sources:
                    page = d.metadata.get("page", 0) + 1
                    st.markdown(f"**Page {page}:** {d.page_content[:300]}...")
        st.session_state.messages.append({"role": "assistant", "content": answer})
else:
    st.info("Upload a PDF to get started.")
