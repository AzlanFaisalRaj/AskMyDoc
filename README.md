# AskMyDoc

A document Q&A app. Upload your own PDF, Word, or text file, ask questions in plain language, and get answers that come only from your document, with the exact passages shown underneath.

Built with Streamlit, LangChain, ChromaDB, and Groq.

## What it does

- Upload one or more files: PDF, DOCX, TXT, MD
- Indexes them in memory (nothing is saved to disk)
- Answers questions using only the retrieved passages from your files
- Shows the source passages and page numbers for each answer
- Says "I could not find the answer in the document." when the answer is not there, instead of guessing
- One click to remove the documents and start over

## How it works

```
Upload -> Load text -> Split into chunks -> Embed -> Store in Chroma (in memory)
Question -> Retrieve top chunks (MMR) -> Prompt LLM with chunks only -> Stream answer + show sources
```

| Step | Choice |
|---|---|
| Chunking | RecursiveCharacterTextSplitter, 1000 characters, 200 overlap |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (runs locally) |
| Vector store | Chroma, in memory, one collection per session |
| Retrieval | MMR, k=4, fetch_k=10, lambda_mult=0.5 |
| LLM | `openai/gpt-oss-20b` via Groq |

## Project structure

```
AskMyDoc/
├── app.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Setup

1. Clone the repo and create a virtual environment:

```bash
git clone (https://github.com/AzlanFaisalRaj/AskMyDoc.git)
cd AskMyDoc
python -m venv venv
```

2. Activate it:

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Add your Groq API key. Create a `.env` file in the project root:

```
GROQ_API_KEY=your_key_here
```

You can get a free key at [console.groq.com](https://console.groq.com). If you skip this step, the app will ask for the key in the sidebar.

5. Run:

```bash
streamlit run app.py
```

The first run downloads the embedding model, so it takes a bit longer.

## Limits

- **Scanned PDFs do not work.** If a PDF is only images, there is no text to read. It needs OCR first. The app shows an error in this case.
- **No chat memory for retrieval.** Each question is searched on its own, so vague follow-ups like "explain that again" retrieve poorly. Ask self-contained questions.
- **Tables and layout are flattened.** Text is extracted as plain text, so complex tables in PDFs can come out messy.
- **Answer quality depends on the retrieved chunks.** If the right passage is not retrieved, the model will say it could not find the answer even though the information exists. Check "Passages used" to see what the model actually saw.
- **Data is lost on restart.** Indexes live in memory only. This is intentional, but you have to re-upload after restarting the app.
- **Your text goes to Groq.** Retrieved passages are sent to the Groq API to generate answers. Do not upload documents you are not allowed to share with a third-party API.

## Possible improvements

- Conversation-aware retrieval (rewrite follow-up questions using chat history)
- OCR support for scanned documents
- Hybrid search (BM25 + vectors)
- Persistent per-user indexes

## Author

Muhammad Azlan Faisal. AI/ML Engineer and Python Developer, Lahore, Pakistan.
