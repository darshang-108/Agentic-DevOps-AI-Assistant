# DevOps AI Assistant · LangGraph edition

Ask questions across indexed engineering guides, source files and GitHub issues.
The Streamlit app opens in **LangGraph agent** mode. Select **Classic RAG** for
the single-pass pipeline. Both run on local Ollama.

## Start

Use Python 3.11 or 3.12. Start Ollama first. In the project directory, use an
existing virtual environment or create one on Windows with these commands.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull mistral
.\.venv\Scripts\python.exe start.py
```

If you already activated a virtual environment and downloaded Mistral, use
`python -m pip install -r requirements.txt` and `python start.py`.
On macOS or Linux use `.venv/bin/python` for the Python commands.
Open http://127.0.0.1:8501. API docs are at http://127.0.0.1:8000/docs.
Use Ctrl+C in the launcher terminal to stop both services.

The first run can download two MiniLM models. The launcher builds the local
sample index only if both index files are absent. Keep your current .env and
vector_store/faiss_index directory when upgrading. A .env file is optional.
The API listens on loopback with the launcher. Set API_KEYS before exposing it
to anyone else. Enter one matching key in the UI if authentication is enabled.

## Try the sample documents

- What happens after code is pushed to GitHub and where is the Docker image deployed?
- How does the app verify a token and where does CI deploy the Docker image?
- Which exact version of Redis is installed in production?

The sample corpus does not state the Redis version. An insufficient-evidence
result is expected for the last question. Expand **Agent activity** to inspect
the completed tool calls, evidence selection, retries and verification.

## Workflow

```mermaid
flowchart TD
    A[Question] --> B[Plan a search]
    B --> C[Search docs, code, issues or all sources]
    C --> D[Grade accumulated evidence]
    D -->|Missing facts and search budget remains| E[Rewrite or switch tool]
    E --> C
    D -->|Enough evidence| F[Draft cited answer]
    D -->|No remaining search| X[Insufficient evidence]
    F -->|Invalid citations or no claims| X
    F -->|Valid citation IDs| G[Check support]
    G -->|Supported| H[Render answer and sources]
    G -->|First rejection| F
    G -->|Second rejection| X
```

The model chooses among four read-only retrieval tools. Each filters the index
before ranking. The graph can retain relevant evidence across searches, switch
tools and use a different query. It never executes shell commands or fetches
live repository data. Each request starts with empty state. Streamlit history
is for display. Include the full question in each turn.

LangGraph uses structured Ollama output for planning, grading, drafting and
checking support. The server validates citation IDs and renders the file labels.
The model's judgment can be wrong. Review cited material before acting on a
recommendation. A single response can involve several model calls, particularly
on CPU. The verifier uses the same model as the drafter.

## Indexing

- Put .md and .txt files in `data/raw_docs/`. Stop the API before rebuilding.
  `python -m vector_store.vector_db` rebuilds the local-docs-only index.
- To include remote documentation, issues, PRs and local source clones, review
  `GITHUB_REPOS` and `LOCAL_REPOS` in `ingestion/build_index.py`, then run
  `python -m ingestion.build_index`. This replaces the index. Set
  `GITHUB_TOKEN` only if needed. External repository clones are separate from
  this source bundle. Place them under the configured paths before a full build.
- Existing V2 indexes work. Old GitHub rows sometimes contain only a generic
  category. A fresh full build records the repository, filename and chunk
  position when available. Row IDs are local to each index snapshot.
- Code search covers the languages your loader already reads. Issues include
  indexed pull requests. When a category is empty the graph can broaden its search.
- The agent takes up to five results per search. It carries up to five relevant
  chunks forward and reviews up to ten records per iteration.

## API

The legacy request with just `question` keeps its two-field response. Select
the graph explicitly when using the API directly.

```powershell
$body = @{
    question = "Where is the Docker image deployed?"
    pipeline = "agentic"
    include_trace = $true
} | ConvertTo-Json
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/ask' -Method Post -ContentType 'application/json' -Body $body
```

For an authenticated API add `-Headers @{"x-api-key"=$env:API_KEY}` with
your client key set locally. Agentic responses include `question`, `answer`,
`outcome`, `sources` and an optional `trace`. Activity contains tool names,
counts and checks. No internal reasoning is returned. Missing evidence returns
an empty sources array. Transport and model errors return a distinct HTTP error.

## Settings

Use .env.example for optional settings. Restart after changing them.

| Setting | Default | Purpose |
| --- | --- | --- |
| OLLAMA_MODEL | mistral | Local model |
| OLLAMA_BASE_URL | http://localhost:11434 | Ollama endpoint, also accepts OLLAMA_HOST |
| AGENT_MODEL | inherits OLLAMA_MODEL | Optional model with JSON schema support |
| AGENT_MAX_SEARCHES | 3 | Search attempts, allowed range 1 to 5 |
| AGENT_TIMEOUT_SECONDS | 420 | Shared time budget for Ollama calls, checked between steps |
| RAG_MODE | hybrid_rerank | Candidate retrieval and ranking |
| RAG_TOP_K | 8 | Classic context limit, agent uses at most five per search |
| API_PORT | 8000 | Local API port |
| DEVOPS_API_URL | http://localhost:8000 | API location for independently launched Streamlit |

On first use, embedding model downloads can extend the time spent in a local
retrieval step. The graph retries one transient Ollama 500, 502 or 503 response
per decision within the existing time budget. Persistent errors surface in the UI.
If memory is limited, select a smaller locally installed structured-output model
with AGENT_MODEL, or try classic mode.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The offline suite runs the actual graph, FAISS, BM25, FastAPI and Streamlit
tests with deterministic model responses. See [the retrieval reference](HYBRID_RAG_UPGRADE.md)
for the four retrieval modes and compatibility notes.
