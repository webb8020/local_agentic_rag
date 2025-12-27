# Local Agentic RAG

Step by step instructions using Claude CLI or IDP to accurately search and cite document database.

A comprehensive guide for building an agentic RAG (Retrieval-Augmented Generation) system that accurately chunks documents, preserves TRUE page numbers for citation, and enables intelligent retrieval with full traceability.

## Features

- **Accurate Chunking**: Claude-powered semantic chunking that keeps topics together
- **Citation Traceability**: TRUE page numbers and paragraph locators for every chunk
- **3 Search Paths**: Choose between CSV keywords, OpenAI embeddings, or local Ollama
- **Agentic Search**: Iterative refinement with synthesized answers and full citations

## Quick Start

1. Read the full guide: [agentic_rag_steps.md](agentic_rag_steps.md)
2. Set up your environment (Python 3.10+, Claude CLI)
3. Place PDFs in `references/pdf/`
4. Run the pipeline

## Search Paths

| Path | Method | Cost | Best For |
|------|--------|------|----------|
| **A** | CSV + Keywords | Free | Citation work, small corpora |
| **B** | OpenAI Embeddings | ~$0.02/1M tokens | Semantic search |
| **C** | Ollama Local | Free | Offline, privacy-sensitive |

## Scripts Included

- `extract_pdfs.py` - PDF to markdown
- `smart_chunk_claude.py` - Semantic chunking
- `add_keywords.py` - Keyword extraction
- `search_chunks.py` - Keyword search
- `generate_embeddings_openai.py` - OpenAI embeddings
- `generate_embeddings_ollama.py` - Ollama embeddings
- `agentic_query.py` - Full agentic RAG

## License

MIT
