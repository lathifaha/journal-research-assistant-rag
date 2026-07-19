import os
import tempfile

import fitz
import streamlit as st

from langchain_core.messages import HumanMessage

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)

from langchain_community.vectorstores import FAISS


# =====================================================
# CONFIG
# =====================================================

st.set_page_config(
    page_title="Journal Research Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Journal Research Assistant")
st.caption(
    "Upload jurnal PDF, ringkas jurnal, dan tanya jawab dengan jurnal menggunakan Gemini + RAG"
)


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def extract_pdf_text(pdf_path):

    text = ""

    doc = fitz.open(pdf_path)

    for page in doc:
        text += page.get_text()

    doc.close()

    return text


def create_vectorstore(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
    )

    chunks = splitter.split_text(text)

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    vectorstore = FAISS.from_texts(
        chunks,
        embedding=embeddings
    )

    return vectorstore


def build_rag_prompt(context, question):

    return f"""
Anda adalah seorang peneliti akademik dan reviewer jurnal ilmiah.

Gunakan hanya informasi yang terdapat pada dokumen.

KONTEKS JURNAL:
{context}

PERTANYAAN:
{question}

Aturan:
- Jawab berdasarkan jurnal.
- Jangan mengarang informasi.
- Jika informasi tidak ditemukan, katakan bahwa informasi tidak tersedia pada jurnal.
- Gunakan bahasa Indonesia formal akademik.
"""
# =====================================================
# RESPONSE EXTRACTION
# =====================================================


def extract_response_text(response):
    """
    Mengubah response Gemini menjadi string biasa.
    """

    try:

        if hasattr(response, "text"):
            value = response.text

            if callable(value):
                return value()

            return value

    except Exception:
        pass

    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        texts = []

        for item in content:

            if isinstance(item, dict):

                if item.get("type") == "text":
                    texts.append(item.get("text", ""))

            else:
                texts.append(str(item))

        return "\n".join(texts)

    return str(content)


# =====================================================
# SESSION STATE
# =====================================================

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "summary" not in st.session_state:
    st.session_state.summary = ""


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.header("⚙️ Pengaturan")

    api_key = st.text_input(
        "Google API Key",
        type="password"
    )

    uploaded_file = st.file_uploader(
        "Upload Jurnal PDF",
        type=["pdf"]
    )

    process_button = st.button(
        "📥 Proses Jurnal"
    )


# =====================================================
# API KEY CHECK
# =====================================================

if not api_key:
    st.info("Masukkan Google API Key terlebih dahulu.")
    st.stop()

os.environ["GOOGLE_API_KEY"] = api_key

client = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite"
)


# =====================================================
# PDF PROCESSING
# =====================================================

if process_button and uploaded_file is not None:

    with st.spinner("Memproses jurnal..."):

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp:

            tmp.write(uploaded_file.read())
            pdf_path = tmp.name

        text = extract_pdf_text(pdf_path)

        vectorstore = create_vectorstore(text)

        st.session_state.vectorstore = vectorstore

        st.success("✅ Jurnal berhasil diproses")


# =====================================================
# SUMMARY SECTION
# =====================================================

if st.session_state.vectorstore:

    st.subheader("📄 Ringkasan Jurnal")

    if st.button("✨ Generate Summary"):

        with st.spinner("Membuat ringkasan..."):

            docs = st.session_state.vectorstore.similarity_search(
                "tujuan penelitian metodologi hasil kesimpulan",
                k=10
            )

            context = "\n\n".join(
                doc.page_content
                for doc in docs
            )

            summary_prompt = f"""
Anda adalah seorang peneliti akademik senior.

Ringkas jurnal berikut secara sistematis.

{context}

Gunakan format:

# Judul Penelitian

# Latar Belakang

# Tujuan Penelitian

# Metodologi

# Dataset

# Hasil Penelitian

# Kesimpulan

# Keterbatasan Penelitian

# Saran Penelitian Selanjutnya
"""

            response = client.invoke(summary_prompt)

            st.session_state.summary = extract_response_text(
                response
            )

    if st.session_state.summary:
        st.markdown(st.session_state.summary)


# =====================================================
# CHAT SECTION
# =====================================================

st.divider()

st.subheader("💬 Chat dengan Jurnal")

if st.session_state.vectorstore is None:

    st.warning(
        "Upload dan proses jurnal terlebih dahulu."
    )

else:

    for msg in st.session_state.messages:

        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input(
        "Tanyakan sesuatu tentang jurnal..."
    )

    if user_prompt:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_prompt
            }
        )

        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.spinner("Mencari jawaban..."):

            docs = st.session_state.vectorstore.similarity_search(
                user_prompt,
                k=4
            )

            context = "\n\n".join(
                doc.page_content
                for doc in docs
            )

            rag_prompt = build_rag_prompt(
                context,
                user_prompt
            )

            response = client.invoke(
                [HumanMessage(content=rag_prompt)]
            )

            answer = extract_response_text(
                response
            )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        with st.chat_message("assistant"):
            st.markdown(answer)