# AI Usage Disclosure

In the spirit of transparency, this document outlines the usage of AI in the development and production hardening of the AI Study Companion RAG system.

## AI-Assisted Files
The following files were generated, expanded, and production-hardened with AI assistance (Jules):
- `src/main.py`: Orchestration logic and CLI arguments for mode selection, model, timeout, output format, and output file.
- `src/ingest.py`: PDF validation, error handling, token-aware sub-chunking with overlap.
- `src/retriever.py`: FAISS vector index management, embedding batching, and index persistence. Loading an index requires the caller to provide its document chunks.
- `src/llm.py`: Centralized LLM interface with structured Pydantic parsing and refusal handling.
- `src/schemas.py`: Data models and field validation (e.g., MCQ answer normalization).
- `src/exceptions.py`: Custom domain exception hierarchy.
- `src/utils.py`: Token counting (`tiktoken`), Markdown/JSON export, and output-file writing.
- `src/summarizer.py`, `src/mcq_generator.py`, `src/planner.py`: Business logic and prompt orchestration for study aids.
- `tests/`: Unit and integration test suites for ingestion, retrieval, schemas, output formatting, and generation.
- `pytest.ini` & `.env.example`: Configuration templates and test discovery settings.
- `README.md` & `AI.md`: Documentation, architecture diagrams, and quickstart guides.

## Human-Designed Core Logic
The following aspects represent the core architectural decisions and human-guided design:
- **System Architecture**: Multi-module design separating ingestion, vector storage, generation, and CLI interface.
- **Structured Outputs**: Using Pydantic schemas with strict typing to eliminate hallucinated JSON formatting errors.
- **RAG Grounding**: Strict prompt constraints grounding all generation in retrieved chunks to prevent factual drift.
- **Index Persistence**: Saving and loading FAISS index files; the caller supplies document chunks when loading.

## Summary
AI was used to assist with implementation, documentation, and review of the repository.
