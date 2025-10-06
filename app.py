import os
import streamlit as st
import google.generativeai as genai
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.schema import Document

# =========================
# Load environment variables
# =========================
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    st.error("❌ Please set GEMINI_API_KEY in your .env file or environment.")
    st.stop()

genai.configure(api_key=GEMINI_API_KEY)

# =========================
# Embedding function (Gemini)
# =========================
def get_embedding(text: str):
    result = genai.embed_content(model="models/text-embedding-004", content=text)
    return result["embedding"]

# =========================
# Custom Embedding Wrapper for Chroma
# =========================
class GeminiEmbeddings:
    def embed_documents(self, texts):
        return [get_embedding(t) for t in texts]

    def embed_query(self, text):
        return get_embedding(text)

# =========================
# Build Vector DB
# =========================
def load_and_index():
    docs = []

    # Load files from ./data/
    for file in os.listdir("./data"):
        path = os.path.join("./data", file)

        if file.endswith(".pdf"):
            from PyPDF2 import PdfReader
            reader = PdfReader(path)
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    docs.append(
                        Document(
                            page_content=text,
                            metadata={"source": f"{file}#page={i+1}"}
                        )
                    )

        elif file.endswith(".docx"):
            import docx
            doc = docx.Document(path)
            for i, para in enumerate(doc.paragraphs):
                if para.text.strip():
                    docs.append(
                        Document(
                            page_content=para.text,
                            metadata={"source": f"{file}#para={i+1}"}
                        )
                    )

    if not docs:
        st.error("⚠️ No documents found in ./data folder.")
        st.stop()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    # Store into Chroma
    vectordb = Chroma.from_documents(
        chunks,
        embedding=GeminiEmbeddings(),
        persist_directory="./chroma_db"
    )
    vectordb.persist()
    return vectordb

# =========================
# Load or create Chroma DB
# =========================
if os.path.exists("./chroma_db"):
    vectordb = Chroma(
        persist_directory="./chroma_db",
        embedding_function=GeminiEmbeddings()
    )
else:
    vectordb = load_and_index()

retriever = vectordb.as_retriever(search_kwargs={"k": 4})

# =========================
# Answer with Gemini (using stable model)
# =========================
def ask_gemini(context, question):
    # Use stable model (no 404 error)
    model = genai.GenerativeModel("gemini-pro")

    prompt = f"""
    You are a financial Q&A assistant.
    Use the following CONTEXT to answer the QUESTION.
    If the answer is not in context, reply exactly: "Not in provided documents".

    CONTEXT:
    {context}

    QUESTION:
    {question}
    """
    response = model.generate_content(prompt)
    return response.text

# =========================
# Streamlit UI
# =========================
st.set_page_config(page_title="Bajaj Finserv Q&A Bot", page_icon="📊", layout="wide")
st.title("📊 Bajaj Finserv Earnings Q&A Chatbot")

query = st.text_input("Ask a question about the quarterly results:")

if st.button("Ask") and query:
    with st.spinner("🔍 Searching documents..."):
        docs = retriever.get_relevant_documents(query)
        context = "\n\n".join([d.page_content for d in docs])
        answer = ask_gemini(context, query)

    st.subheader("✅ Answer")
    st.write(answer)

    st.subheader("📚 Sources")
    for doc in docs:
        snippet = doc.page_content[:200].replace("\n", " ")
        st.write(f"- **{doc.metadata.get('source', 'unknown')}** → {snippet}...")