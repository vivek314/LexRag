# LexRAG

A document chatbot that shows the exact passage behind every answer, and says so when the answer isn't there.

**Live demo:** https://lexrag-eight.vercel.app

Ask it about India's Income-tax Act, 2025, or add your own PDF, DOCX, TXT files or website.

## What it does

- **Opens the real page.** Each fact links to the PDF page it came from, with the matching sentence highlighted on it.
- **Refuses to guess.** If the documents don't hold the answer, it says so.
- **Knows which law is current.** Ask about "80C" from the repealed 1961 Act and it answers from Section 123 of the 2025 Act.
- **Reads your files and websites.** Up to 5 documents, asked together. Websites are read up to 8 linked pages deep, following `robots.txt`. Nothing is stored on the server.
- **Shows its working.** "How it found this" lists every passage it read, with the score from each search.
- **Suggests what to ask next**, from the same passages.
- **Keeps working when a model is retired.** It moves to the next model or provider. If none respond, it still shows the best passages.

## How it works

```
question -> old terms updated -> keyword search + meaning search -> results merged
         -> current law first -> best passages -> AI answers from those only -> streamed with sources
```

| Part | File |
|---|---|
| API and page (FastAPI) | `api/index.py` |
| Search: BM25 + vectors, merged by rank | `src/live/search.py`, `src/live/engine.py` |
| Old law to new law | `src/live/law.py` |
| PDF, DOCX, TXT and web page reading | `src/live/ingest.py`, `src/live/textsplit.py` |
| Prompt, refusals, streaming | `src/live/chat.py` |
| Groq, OpenAI and Claude, with fallback | `src/live/llm.py` |
| Web page (HTML, CSS and JavaScript modules, no build step) | `web/` |
| Page drawing and highlights, using [PDF.js](https://mozilla.github.io/pdf.js/) | `web/pdfpage.js`, `web/match.js` |

Vectors come from small static word vectors that run inside the app, so search needs no vector database and no embedding API.

## Run it

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key        # or OPENAI_API_KEY, or ANTHROPIC_API_KEY
uvicorn api.index:app --port 8000   # open http://localhost:8000
```

On Windows PowerShell, set the key with `$env:GROQ_API_KEY="your_key"`.

## Deploy to Vercel

1. Add one AI key under Project > Settings > Environment Variables.
2. Run `vercel --prod`, or push if the project is linked to GitHub.
3. Open `/api/health`. `ai_key_set` should be `true`.

## Test it

```bash
pytest tests/test_live.py              # 29 tests, no key needed
python scripts/eval_live_search.py     # search quality on 48 questions
```

| Way of searching | Found the sentence that answers the question | Put repealed law first |
|---|---|---|
| By meaning only | 28 of 48 | 2 of 8 traps |
| By keywords only | 38 of 48 | 3 of 8 traps |
| **LexRAG** | **44 of 48** | **0 of 8 traps** |

We wrote the questions ourselves and tuned on most of them, so treat this as a health check, not a benchmark. It measures search, not the wording of answers.

## Use your own documents

Edit `scripts/build_live_kb.py` to read your files, then run it. It writes the knowledge base to `kb/`.

The earlier FAISS and cross-encoder version, with its own evaluation, is described in [docs/LOCAL_PIPELINE.md](docs/LOCAL_PIPELINE.md).

Answers explain the documents and aren't tax or legal advice.
