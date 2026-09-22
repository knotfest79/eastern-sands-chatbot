# Eastern Sands Motel Chatbot API

Standalone AI chatbot backend for Eastern Sands Motel.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Run

```bash
uvicorn app.main:app --reload
```

API docs available at http://localhost:8000/docs

## Endpoints

- `GET /health` — service health status.
- `GET /api/v1/knowledge/status` — public knowledge summary (loaded flag, motel name, knowledge version, last updated). Does not expose the full knowledge file.
- `POST /api/v1/chat` — send a guest message and receive an answer. Request body: `message` (required, ≤1000 chars) and optional `conversation_history` (≤10 messages, roles `user`/`assistant` only). Response includes `answer`, `source`, `requires_staff_contact`, and `booking_url` when relevant.

## Chat modes

The chatbot runs in one of two modes, selected with `CHAT_MODE`:

- `CHAT_MODE=local` (default): a deterministic responder answers from `app/knowledge/eastern_sands.json`. No API key is required.
- `CHAT_MODE=llm`: uses a configured LLM provider. Set `LLM_PROVIDER=openai` or `LLM_PROVIDER=anthropic` with the matching API key and model.

### Local mode (no API key)

```bash
CHAT_MODE=local uvicorn app.main:app --reload
```

### LLM mode (OpenAI)

```env
CHAT_MODE=llm
LLM_PROVIDER=openai
OPENAI_API_KEY=your-openai-api-key
OPENAI_MODEL=gpt-4o-mini
```

### LLM mode (Anthropic)

```env
CHAT_MODE=llm
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your-anthropic-api-key
ANTHROPIC_MODEL=claude-3-5-haiku-20241022
```

Optional: `LLM_TIMEOUT_SECONDS` (default 30) controls the LLM request timeout.

API keys are loaded from `.env` (ignored by Git) and are never placed in source code, logs, or responses. The server-side system prompt is built from the approved motel knowledge and never sent to the client. In `llm` mode, invalid or missing provider configuration fails application startup with a clear error.

## Knowledge layer

Motel information is stored in `app/knowledge/eastern_sands.json`. The JSON is validated against Pydantic schemas in `app/schemas/knowledge.py` and loaded once at startup by `app/knowledge/loader.py`. A missing, malformed, or schema-invalid file fails application startup with a clear error. Unconfirmed items in the knowledge file are answered by directing the guest to the motel.

## Test

```bash
pytest
```
