# 📚 Journal Research Assistant

A Streamlit-based Research Assistant that uses Retrieval-Augmented Generation (RAG) and Google Gemini to analyze academic papers.

## Features

- Upload academic journal PDFs
- Automatic PDF text extraction using PyMuPDF
- Vector database creation with FAISS
- Semantic search using Gemini Embeddings
- Journal summarization
- Interactive question-answering based on uploaded papers
- Research-oriented responses in academic Indonesian

## Tech Stack

- Python
- Streamlit
- LangChain
- Google Gemini
- FAISS
- PyMuPDF

## Installation

```bash
pip install -r requirements.txt
```

## Run Application

```bash
streamlit run ta2.py
```

## Usage

1. Enter your Google Gemini API Key
2. Upload a journal PDF
3. Click **Process Journal**
4. Generate Summary
5. Ask questions about the journal

## Project Structure

```text
.
├── ta2.py
├── README.md
├── requirements.txt
└── data/
```

## Future Improvements

- Multi-document RAG
- Citation-aware answers
- Reference extraction
- Automatic literature review generation
- Research gap identification

## Author

Lathifah Alfat
Senior Lecturer | NLP & AI Researcher