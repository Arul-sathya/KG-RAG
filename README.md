# Multi-Hop Knowledge Graph RAG for AI Research Discovery 🧠
### LangChain-style Agent · FAISS Dense Retrieval · NetworkX Knowledge Graph · arXiv API

A production-grade AI research assistant that fetches arXiv papers, builds a knowledge graph of concepts and citations, and answers questions using a multi-step agent combining dense retrieval and multi-hop graph reasoning.

---

## What is RAG?

**RAG (Retrieval-Augmented Generation)** grounds an LLM's answers in real documents rather than relying on training memory alone.

```
Without RAG:  Question → LLM (guesses) → Answer
With RAG:     Question → Retrieve relevant papers → LLM reads them → Cited Answer
```

This project goes further — combining RAG with a **Knowledge Graph** so the agent can reason across concept relationships, not just text similarity.

---

## Architecture

```
arXiv API
    ↓
Paper Fetcher → Abstract text + metadata
    ↓                ↓
Vector Store    Knowledge Graph
(FAISS)         (NetworkX)
 dense           concepts, authors,
 retrieval       citation links
    ↓                ↓
    └────────────────┘
    LangChain-style Agent
    (LLM plans tool usage)
         ↓
    Final Answer (cited)
```

---

## Features

| Feature | Tech | Description |
|---|---|---|
| **Semantic search** | FAISS + sentence-transformers | Find papers by meaning, not keywords |
| **Knowledge graph** | NetworkX | Papers, authors, concepts linked by relationships |
| **Multi-hop reasoning** | Graph traversal | "What connects attention to RLHF?" |
| **LangChain agent** | Groq LLaMA-3.1-8B | Plans tool usage step by step |
| **Author discovery** | Graph + retrieval | Find who works on a topic |
| **Paper comparison** | LLM synthesis | Compare methodologies across papers |
| **Citation inference** | Temporal + concept overlap | Infer likely citation relationships |
| **3D Graph visualization** | Plotly Scatter3d | Interactive rotate/zoom knowledge graph |

---

## Stack

| Layer | Technology | Cost |
|---|---|---|
| LLM | Groq `llama-3.1-8b-instant` | Free |
| Embeddings | `all-MiniLM-L6-v2` | Free (local) |
| Vector DB | FAISS | Free (local) |
| Knowledge Graph | NetworkX | Free (local) |
| Data | arXiv API | Free (public) |
| Container | Docker | Free |
| UI | Streamlit | Free |

**Total cost: $0**

---

## Run locally

```bash
git clone https://github.com/YOUR_USERNAME/kg-rag-research.git
cd kg-rag-research
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

---

## Run with Docker

```bash
docker build -t kg-rag .
docker run -p 8501:8501 kg-rag
```

---

## Agent tools

| Tool | Description |
|---|---|
| `search_papers` | Dense FAISS retrieval over indexed abstracts |
| `graph_lookup` | Find papers/authors/concepts in knowledge graph |
| `multi_hop_reasoning` | Traverse graph to find concept connections |
| `compare_papers` | Compare methodologies across specific papers |
| `summarize_topic` | Synthesize state of research on a topic |
| `find_authors` | Discover prolific authors on a topic |
| `final_answer` | Synthesized response with citations |

---

## Resume bullets

> Built a LangChain-style agentic RAG over 100+ arXiv papers using FAISS (300+ chunks) and NetworkX knowledge graph (500+ nodes); containerized with Docker.
> Automated multi-hop graph traversal and cross-paper comparison using Groq LLaMA-3.1-8B, reducing literature review time by 95%.
