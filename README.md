# SOP Generation Agent

A fully local, privacy-first writing assistant that learns your writing style from your existing documents and generates new SOPs, scholarship essays, motivation letters, and any other application writing — all running on your own machine with no data sent anywhere.

---

## What it does

You upload your own SOPs or writing samples. The system reads them, learns how you write — your tone, sentence rhythm, vocabulary, storytelling style — and uses that as a reference whenever you ask it to write something new. You can use it for full SOPs, individual scholarship questions, motivation letters, or anything else. Just describe what you need in plain language.

Everything runs locally. Your documents never leave your computer.

---

## Interface

### Uploading SOPs to learn your writing style*
![SOP Generation Agent Interface](images/ingest_tab.png)

### Writing a new SOP using your learned style as reference
![SOP Generation Agent Generate](images/generate_tab.png)

---

## How it works

```
Your documents → text chunks → embeddings → ChromaDB (stored on disk)
                                                        │
Your prompt ────────────────────────────────────────────┤
                                                        ▼
                                          top-k most relevant chunks
                                                        │
                                                        ▼
                                          Ollama (local LLM) generates
                                                        │
                                                        ▼
                                              Output in your voice
```

---

## Project structure

```
sop-agent/
├── app.py            Streamlit UI
├── ingest.py         Reads and chunks uploaded files
├── embed.py          Generates embeddings (all-MiniLM-L6-v2)
├── vectorstore.py    Stores and retrieves from ChromaDB
├── generator.py      Talks to Ollama, streams the output
├── prompts.py        All prompt templates
├── utils.py          Text cleaning, chunking, PDF export
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Install Python 3.11

Python 3.11 is recommended. Newer versions (3.12+) may have compatibility issues with some ML libraries.

```bash
# macOS (with Homebrew)
brew install python@3.11

# Windows
# Download from https://www.python.org/downloads/release/python-3119/
# Check "Add Python to PATH" during installation
```

### 2. Install Ollama

Ollama runs the AI model locally on your machine.

```bash
# macOS
brew install ollama

# Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows
# Download from https://ollama.com/download
```

Start Ollama and pull a model. Keep this terminal open while using the app.

```bash
brew services start ollama   # macOS (runs in background)
# or
ollama serve                 # any OS (keep terminal open)

# Then pull a model (pick one)
ollama pull llama3           # 4.7 GB — best quality
ollama pull mistral          # 4.1 GB — good alternative
ollama pull phi3             # 2.3 GB — faster, uses less memory
```

### 3. Set up the project

```bash
# Clone or download the project
git clone https://github.com/YOUR_USERNAME/sop-agent.git
cd sop-agent

# Create a virtual environment with Python 3.11
/opt/homebrew/bin/python3.11 -m venv .venv   # macOS
python3.11 -m venv .venv                      # Linux
py -3.11 -m venv .venv                        # Windows

# Activate it
source .venv/bin/activate    # macOS / Linux
.venv\Scripts\activate       # Windows

# Install dependencies
pip install -r requirements.txt
```

### 4. Run the app

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

> Always use `python -m streamlit run app.py` rather than just `streamlit run app.py`. This ensures the app uses your virtual environment's packages.

---

## Usage

### Step 1 — Upload your documents

Go to the **Ingest SOPs** tab. Upload any writing samples you have — your existing SOPs, scholarship essays, personal statements. PDF and TXT files both work.

Click **Index SOPs**. The system reads your files, splits them into chunks, and stores them. This only needs to be done once — the index persists across restarts.

Aim for at least 3 to 5 documents for good style learning. More is better.

### Step 2 — Write your prompt

Go to the **Generate SOP** tab. Describe what you need in the text box. Be specific about the format, questions, and word limits.

**Example — full SOP:**
```
Write a complete SOP for the Masters in Management Analytics program
at the University of Toronto.

Background: BSc in Computer Science from BUET, 2 years at Pathao as
a data analyst, thesis on churn prediction using XGBoost.
Career goal: data analytics leadership role in fintech.
```

**Example — scholarship questions:**
```
Write answers for a scholarship application. Each answer must be
under 200 words. Label them Q1, Q2, Q3, Q4.

Q1 - Tell us about yourself
Q2 - Why do you deserve this scholarship?
Q3 - How will this degree help your career?
Q4 - What are your plans after graduation?

Tone: genuine and personal.
```

### Step 3 — Adjust settings (optional)

In the sidebar you can change:

- **Tone** — storytelling, formal, or concise
- **top-k** — how many of your writing chunks to use as reference (5 is a good default)
- **Temperature** — higher means more creative, lower means more consistent

### Step 4 — Export

Download the output as a TXT file or export as PDF directly from the app.

---

## Prompt tips

The more specific your prompt, the better the output.

| Instead of | Write |
|---|---|
| Write an SOP for MIT | Write an SOP for MIT MEng Computer Science. Highlight my distributed systems experience and open source work. Goal: software engineer at a research lab. |
| Answer the scholarship questions | Answer Q1 through Q4, each under 150 words. Q1 asks about my background, Q2 about challenges I have overcome... |

Always include word limits if the application has them. The model will respect them.

---

## Sidebar settings explained

| Setting | What it does |
|---|---|
| Model | Which Ollama model to use. llama3 gives the best results. |
| Style name | Each style name is a separate collection in ChromaDB. Use different names if you want to keep different writing styles separate. |
| Tone | Changes the writing register. Storytelling works well for most applications. |
| top-k | Number of chunks retrieved from your documents to use as style reference. 5 is a good default. |
| Temperature | How creative the output is. 0.7 to 0.8 works well for most cases. |

---

## Troubleshooting

**Ollama not running**
Make sure `ollama serve` is running in a separate terminal, or run `brew services start ollama` on macOS.

**No models found**
Run `ollama pull llama3` and wait for the download to finish.

**Still using wrong Python after activating venv**
Run `which python` — it should show a path inside your `.venv` folder. If not, re-run `source .venv/bin/activate`.

**PDF files not reading**
Run `pip install pymupdf`. If that fails, try `pip install pdfplumber`.

**Generation is very slow**
Switch to `phi3` in the sidebar — it is smaller and much faster while still producing good output.

**Package installation errors on Python 3.12 or 3.13**
Use Python 3.11 as described in the setup section. Most ML libraries do not yet have stable builds for newer versions.

---

## For people cloning this repo

You need to bring your own writing samples. The `chroma_db/` folder (vector database) and any personal documents are not included in this repository.

After cloning:
1. Follow the setup steps above
2. Upload your own SOP or writing samples in the Ingest tab
3. Start generating

---

## Tech stack

- [Streamlit](https://streamlit.io) — UI
- [Ollama](https://ollama.com) — local LLM inference
- [sentence-transformers](https://www.sbert.net) — embeddings (all-MiniLM-L6-v2)
- [ChromaDB](https://www.trychroma.com) — vector database
- [PyMuPDF](https://pymupdf.readthedocs.io) — PDF text extraction
- [ReportLab](https://www.reportlab.com) — PDF export

---

## License

MIT
