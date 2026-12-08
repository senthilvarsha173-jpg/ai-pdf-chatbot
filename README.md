# AI PDF Chatbot (RAG)

A Streamlit app that answers questions about an uploaded PDF using Retrieval-Augmented Generation (RAG), with the source pages shown for each answer.

## Features
- Upload a PDF and chat with it
- Answers are restricted to the document's content
- Shows the retrieved passages and page numbers

## Tech stack
Python, Streamlit, LangChain, OpenAI (GPT-4o-mini, text-embedding-3-small), FAISS

## How it works
1. `PyPDFLoader` extracts the text from the PDF.
2. The text is split into 1000-character chunks with 150 overlap.
3. Chunks are embedded and stored in a FAISS index.
4. The 4 chunks closest to your question are sent to GPT-4o-mini, which answers from them.

## Setup
You need Python 3.10 or newer and an OpenAI API key.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and put your key in it:

```
OPENAI_API_KEY=your-api-key-here
```

Run the app:

```bash
streamlit run app.py
```

## Project structure
```
ai-pdf-chatbot/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Limitations
- Scanned (image-only) PDFs are not supported.
- Each question is answered on its own; follow-ups don't use earlier chat turns.
