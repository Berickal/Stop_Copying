# Evaluation web app (user study)

Flask application for an AI-assisted programming study. Participants complete coding tasks with an embedded chat assistant. **Group A** receives a system prompt based on `INVISIBLE_CHARACTER.txt`; **Group B** is a control (no system prompt). Events (copy/paste), chat, submissions, and surveys are stored in SQLite (`study.db`).

## Layout

Run this app from **`src/eval`**. Group A’s system prompt is read from **`INVISIBLE_CHARACTER.txt`** in the same directory as `app.py`. Use **`src/eval`** as the canonical copy so that file is present next to the app.

## Requirements

- Python 3.11+ (3.12 used in Docker)
- `OPENAI_API_KEY` with access to the configured chat model

Install dependencies:

```bash
cd src/eval
pip install -r requirements.txt
```

## Configuration (environment)

| Variable | Purpose | Default |
|----------|---------|---------|
| `OPENAI_API_KEY` | OpenAI API key (required) | — |
| `SECRET_KEY` | Flask session signing | `study-secret-key-change-me` |
| `ADMIN_PASSWORD` | Password for `/admin` login | `studyadmin` |
| `OPENAI_MODEL` | Model id for chat | `gpt-5.2-codex` |
| `PORT` | HTTP port | `5050` |
| `FLASK_HOST` | Bind address (`0.0.0.0` for Docker/LAN) | `127.0.0.1` |

Copy `.env.example` to `.env` in this directory and fill in secrets if you like; export variables work the same.

## Run locally

```bash
cd src/eval
export OPENAI_API_KEY="sk-..."
python app.py
```

Open [http://127.0.0.1:5050](http://127.0.0.1:5050). The first run creates `study.db` next to `app.py`.

## Docker

Build context is **`src`** so the `eval/` tree (including `INVISIBLE_CHARACTER.txt`) is included in the image.

From **`src/eval`**:

```bash
export OPENAI_API_KEY="sk-..."
docker compose up --build
```

From the **repository root**:

```bash
export OPENAI_API_KEY="sk-..."
docker compose -f src/eval/docker-compose.yml up --build
```

The app listens on port **5050** inside the container; host port defaults to **5050** (override with `PORT` when invoking compose).

SQLite is written to `/app/eval/study.db` in the container. To keep data on the host, create an empty file on the host (`touch study.db` in `src/eval`) and add a bind mount under the `eval` service in `docker-compose.yml`, for example `volumes: ["./study.db:/app/eval/study.db"]`, so Docker does not create a directory at that path by mistake.

## Routes (overview)

- `/` — Landing, consent, pseudo, group **A** or **B**
- `/study/<task_id>` — Task workspace and chat (`warmup`, `task1`, `task2`)
- `/survey/<task_id>` — Post-task Likert and comprehension (where configured)
- `/final` — Final survey
- `/complete` — Thank-you page
- `/api/chat`, `/api/event` — JSON APIs used by the task UI
- `/admin` — Admin login and dashboard (CSV export, per-session inspection)

Change default admin credentials before any real deployment.

## Data model

SQLite tables include `participants`, `chat_messages`, `code_events`, `task_submissions`, `task_surveys`, and `final_surveys`. Admin export produces a single CSV for analysis.
