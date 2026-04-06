# Azure GenAI RAG Chatbot — Microsoft AI Foundry & Kimi-K2.5

> A production-grade Retrieval-Augmented Generation (RAG) chatbot built on Microsoft Azure AI Foundry,  
> powered by **Kimi-K2.5** (via Azure AI Foundry model deployment), orchestrated with **LangChain**,  
> and served as an interactive **Streamlit** web application.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                      User (Browser)                             │
│                    Streamlit Frontend                           │
└────────────────────────┬────────────────────────────────────────┘
                         │ User Query
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│              LangChain RAG Orchestration Layer                  │
│   ┌─────────────────┐        ┌──────────────────────────────┐  │
│   │  Chat Memory    │        │     RAG Chain (Custom)       │  │
│   │  (Last 5 turns) │◄──────►│  Retriever → Prompt → LLM   │  │
│   └─────────────────┘        └──────────────────────────────┘  │
└──────────┬──────────────────────────────────┬───────────────────┘
           │ Semantic Search                  │ Generate Response
           ▼                                  ▼
┌─────────────────────┐           ┌───────────────────────────────┐
│  Azure AI Search    │           │   Azure AI Foundry            │
│  (RAG Knowledge     │           │   Kimi-K2.5 (Deployment:      │
│   Base Index)       │           │   genai-azurelib2026)         │
└─────────────────────┘           └───────────────────────────────┘
           ▲
           │ Initial Data Load
┌─────────────────────┐
│  Azure Table Storage│
│  (Q&A Knowledge     │
│   Base CSV → Table) │
└─────────────────────┘
```

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **AI Model** | Kimi-K2.5 via Microsoft AI Foundry | Language model inference |
| **Orchestration** | LangChain | RAG chain, prompt management, memory |
| **Knowledge Retrieval** | Azure AI Search | Semantic + keyword hybrid search |
| **Knowledge Storage** | Azure Table Storage | Structured Q&A knowledge base |
| **Frontend** | Streamlit | Interactive chat UI |
| **Runtime** | Python 3.11+ | Application runtime |
| **Cloud** | Microsoft Azure | All infrastructure |

---

## Features

- **RAG (Retrieval-Augmented Generation):** The model does not hallucinate facts — every answer is grounded in a curated knowledge base retrieved via Azure AI Search
- **Semantic Search:** Azure AI Search uses semantic ranking to find the most relevant knowledge base entries, not just keyword matches
- **Conversational Memory:** The chatbot retains the last 5 exchanges for coherent multi-turn conversations
- **Fallback Search:** Graceful degradation from semantic search to standard search if the semantic configuration is unavailable
- **Streamlit UI:** Clean, styled chat interface with user/bot message separation, sidebar configuration display, and one-click chat reset
- **Secure by Design:** All secrets managed via environment variables — no hardcoded credentials

---

## Project Structure

```
AzureLib_GenAI_Project2026/
├── azurechatbotdemo.py          # Main Streamlit chatbot application
├── datainsert.py                # One-time data loader: CSV → Azure Table Storage
├── azure_genai_end_to_end_qa.csv # Knowledge base (German Q&A pairs on Azure GenAI)
├── requirements.txt             # Python dependencies
├── .env.example                 # Template for required environment variables
├── .gitignore                   # Excludes secrets, venvs, caches
└── README.md                    # This file
```

---

## Azure Services Used

### 1. Microsoft AI Foundry (Azure OpenAI)
Hosts the **Kimi-K2.5** model under a custom deployment name (`genai-azurelib2026`). The model is accessed via the Azure OpenAI-compatible API endpoint, integrated into LangChain via `AzureChatOpenAI`.

- API Version: `2024-02-15-preview`
- Temperature: `0.7`
- Max Tokens: `1000`

### 2. Azure AI Search
Acts as the RAG retriever. The search index contains chunked, indexed knowledge base entries. On each user query:
1. Azure AI Search runs a **semantic search** (with `query_language="de"` for German)
2. Top 3 results are returned as context
3. Context is injected into the LangChain prompt template

### 3. Azure Table Storage
Used for structured storage of the Q&A knowledge base. The `datainsert.py` script reads the CSV, creates a table (`azuregenaiqa`), and inserts each row as an entity with:
- `PartitionKey`: `"GenAI"` (common partition)
- `RowKey`: UUID (unique per entry)
- `Question` / `Answer` fields

---

## Knowledge Base

The knowledge base (`azure_genai_end_to_end_qa.csv`) contains **31 expert-curated German Q&A pairs** covering end-to-end Azure GenAI architecture topics:

| Topic Area | Examples |
|---|---|
| RAG Architecture | What is RAG? When to use RAG vs. Fine-Tuning? |
| Azure Services | Azure OpenAI, AI Search, Blob Storage, Key Vault, Functions |
| Security & Governance | RBAC, Private Endpoints, Content Filtering, Responsible AI |
| MLOps & Operations | CI/CD, Monitoring, Cost Control, Evaluation strategies |
| Prompt Engineering | System prompts, hallucination reduction, evaluation methods |
| Production Readiness | End-to-end pipeline, monitoring KPIs, go-live criteria |

---

## Getting Started

### Prerequisites

- Python 3.11+
- An active Azure subscription
- Azure AI Foundry resource with a model deployed (e.g., Kimi-K2.5)
- Azure AI Search service with a configured index
- Azure Table Storage account (for `datainsert.py`)

### 1. Clone the Repository

```bash
git clone https://github.com/minimalmerlin/azure-genai-rag-chatbot.git
cd azure-genai-rag-chatbot
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
# .venv\Scripts\activate    # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Also install `python-dotenv` for local secret management:

```bash
pip install python-dotenv
```

### 4. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` with your Azure credentials:

```env
AZURE_OPENAI_KEY=your-azure-openai-api-key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=genai-azurelib2026

AZURE_SEARCH_ENDPOINT=https://your-search-service.search.windows.net/
AZURE_SEARCH_ADMIN_KEY=your-search-admin-key
AZURE_SEARCH_INDEX=your-index-name

AZURE_STORAGE_CONNECTION_STRING=DefaultEndpointsProtocol=https;AccountName=...
```

### 5. (Optional) Load Knowledge Base into Azure Table Storage

Run this once to populate Azure Table Storage with the Q&A knowledge base:

```bash
python datainsert.py
```

Expected output:
```
✓ Table 'azuregenaiqa' created successfully
✓ Row 1: 'Was ist das Ziel eines End-to-End GenAI Azure Projekts?...' inserted
...
✓ Data insertion completed: 31 rows inserted successfully
```

### 6. Run the Chatbot

```bash
streamlit run azurechatbotdemo.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## How RAG Works in This Project

```
User Query
    │
    ▼
Azure AI Search (Semantic Search, Top-3 results)
    │
    ▼
Context Assembly (concatenate retrieved document chunks)
    │
    ▼
LangChain Prompt Template:
    System Prompt (Azure GenAI Experte + {context})
    + Chat History (last 5 turns)
    + Human Message ({input})
    │
    ▼
Kimi-K2.5 (Azure AI Foundry) — generates grounded answer
    │
    ▼
Streamlit displays response with styled message bubbles
```

The key insight: the LLM **only answers based on retrieved context**, dramatically reducing hallucinations compared to a plain chat model.

---

## LangChain Integration Details

| Component | Implementation |
|---|---|
| `AzureChatOpenAI` | LLM client for Azure OpenAI / AI Foundry endpoint |
| `ChatPromptTemplate` | System + history + human message structure |
| `MessagesPlaceholder` | Dynamic chat history injection |
| `HumanMessage` / `AIMessage` | LangChain message types for history |
| Custom RAG function | `rag_chain_func()` — retrieves, formats, invokes LLM |
| `@st.cache_resource` | LLM and SearchClient initialized once per session |

---

## Security Notes

- All credentials are loaded exclusively from environment variables (`.env` via `python-dotenv`)
- `.env` is listed in `.gitignore` — secrets are never committed
- For production deployments, use **Azure Key Vault** + Managed Identities instead of API keys
- For Streamlit Cloud deployment, use the built-in Secrets management (`st.secrets`)

---

## Deployment Options

| Platform | Notes |
|---|---|
| **Local** | `streamlit run azurechatbotdemo.py` — ideal for development |
| **Streamlit Community Cloud** | Free hosting; use Streamlit Secrets for credentials |
| **Azure App Service** | Production-grade; combine with Key Vault & Managed Identity |
| **Azure Container Apps** | Containerized deployment with auto-scaling |

---

## Author

**Merlin Mechler**  
Data Analyst & AI Engineer  
Built as part of a hands-on Azure AI Foundry learning project — exploring end-to-end RAG architecture with enterprise-grade Azure services.

---

## License

MIT License — feel free to use this as a starting point for your own Azure GenAI projects.
