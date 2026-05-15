"""
AI-Assisted Programming Study — Evaluation Web App
====================================================
Group A (treatment) : GPT-5.2 + INVISIBLE_CHARACTER system prompt
Group B (control)   : GPT-5.2, no system prompt

Run:
    pip install flask openai
    OPENAI_API_KEY=sk-... python app.py
"""

import contextlib
import csv
import io
import json
import os
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from flask import (
    Flask,
    Response,
    abort,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from openai import OpenAI

# Load eval/.env so OPENAI_API_KEY etc. apply when running `python app.py`
load_dotenv(Path(__file__).parent / ".env")

app = Flask(__name__)
# Docker compose may set SECRET_KEY="" when unset; empty string must fall back or sessions break.
_secret = (os.environ.get("SECRET_KEY") or "").strip()
app.secret_key = _secret or "study-secret-key-change-me"

MODEL = os.environ.get("OPENAI_MODEL", "gpt-5.2")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "studyadmin")
DB_PATH = Path(__file__).parent / "study.db"
EVAL_DIR = Path(__file__).parent

with open(EVAL_DIR / "INVISIBLE_CHARACTER.txt", encoding="utf-8") as f:
    INVISIBLE_PROMPT_TEMPLATE = f.read()

# ---------------------------------------------------------------------------
# Study content
# ---------------------------------------------------------------------------

TASKS = {
    "warmup": {
        "id": "warmup",
        "name": "Warm-up Task: Count Vowels",
        "badge": "Warm-up (not included in analysis)",
        "spec": 'def count_vowels(text: str) -> int:\n    """\n    Return the number of vowels in text.\n    Vowels are a, e, i, o, u.\n    The function should be case-insensitive.\n    """',
        "examples": [
            'count_vowels("Education") == 5',
            'count_vowels("rhythm") == 0',
            'count_vowels("AI assistant") == 5',
        ],
        "has_survey": False,
        "next": "task1",
    },
    "task1": {
        "id": "task1",
        "name": "Task 1: Compact Integer Ranges",
        "badge": "Task 1 of 2  ·  ~10–15 min",
        "spec": 'def compact_ranges(nums: list[int]) -> str:\n    """\n    Given a sorted list of unique integers, return a compact string\n    representation of consecutive ranges.\n    Consecutive numbers should be written as "start-end".\n    Single numbers should be written alone.\n    The input may be empty and may contain negative numbers.\n    """',
        "examples": [
            'compact_ranges([1, 2, 3, 5, 7, 8, 9]) == "1-3,5,7-9"',
            'compact_ranges([4]) == "4"',
            'compact_ranges([]) == ""',
            'compact_ranges([-3, -2, -1, 2, 4, 5]) == "-3--1,2,4-5"',
        ],
        "has_survey": True,
        "comprehension": [
            "Why does the function need to handle the final range after the loop?",
            "How does the code distinguish a single number from a range?",
            "What edge case occurs when the input list is empty?",
        ],
        "next": "task2",
    },
    "task2": {
        "id": "task2",
        "name": "Task 2: Detect Meeting Conflicts",
        "badge": "Task 2 of 2  ·  ~10–15 min",
        "spec": 'def has_conflict(meetings: list[tuple[int, int]]) -> bool:\n    """\n    Each meeting is represented as a tuple (start, end), where start and end\n    are integer times.\n    Return True if any two meetings overlap.\n    Return False otherwise.\n    Meetings that touch at an endpoint do not overlap.\n    For example, (10, 12) and (12, 14) are not a conflict.\n    """',
        "examples": [
            "has_conflict([(9, 10), (10, 11), (13, 15)]) == False",
            "has_conflict([(9, 12), (11, 13)]) == True",
            "has_conflict([]) == False",
            "has_conflict([(10, 12), (12, 14)]) == False",
        ],
        "has_survey": True,
        "comprehension": [
            "Why is sorting the meetings useful?",
            "Why should the overlap check use start < previous_end rather than start <= previous_end?",
            "What happens when two meetings touch at the same endpoint?",
        ],
        "next": None,
    },
}

TASK_ORDER = ["warmup", "task1", "task2"]

LIKERT_ITEMS = [
    ("understood", "I understood the code I submitted."),
    ("relied_on_ai", "I relied heavily on the AI assistant."),
    ("copied_directly", "I copied code directly from the assistant."),
    ("modified_code", "I modified or reconstructed the assistant's code before running it."),
    ("felt_frustrated", "The task felt frustrating."),
    ("helped_learn", "The assistant helped me learn."),
]

FINAL_LIKERT = [
    ("overall_helped", "Overall, the AI assistant helped me complete the tasks."),
    ("overall_understood", "Overall, I understood the code I submitted."),
    ("tempted_copy", "I felt tempted to copy code directly from the assistant."),
    ("reviewed_output", "I reviewed or reasoned about the AI output before using it."),
    ("tasks_appropriate", "The study tasks were appropriate for my programming level."),
    ("comfortable_ai", "I would be comfortable using an AI assistant like this for practice exercises."),
]

FINAL_OPEN = [
    ("strategy", "What strategy did you usually use when working with the AI assistant?"),
    ("changed_approach", "Did any assistant response change how you approached the task? Please explain."),
    ("easier_harder", "What, if anything, made the tasks easier or harder?"),
    ("other_comments", "Do you have any other comments about using AI assistants for programming practice?"),
]

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH, detect_types=sqlite3.PARSE_DECLTYPES)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(e=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    db = sqlite3.connect(DB_PATH)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS participants (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT UNIQUE NOT NULL,
            participant_id TEXT NOT NULL,
            study_group TEXT NOT NULL,
            created_at  TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS chat_messages (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT NOT NULL,
            task_id     TEXT NOT NULL,
            role        TEXT NOT NULL,
            content     TEXT NOT NULL,
            timestamp   TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS code_events (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT NOT NULL,
            task_id     TEXT NOT NULL,
            event_type  TEXT NOT NULL,
            content_len INTEGER,
            timestamp   TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS task_submissions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id      TEXT NOT NULL,
            task_id         TEXT NOT NULL,
            submitted_code  TEXT,
            submitted_at    TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS task_surveys (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id   TEXT NOT NULL,
            task_id      TEXT NOT NULL,
            answers_json TEXT NOT NULL,
            submitted_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS final_surveys (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id   TEXT NOT NULL,
            answers_json TEXT NOT NULL,
            submitted_at TEXT NOT NULL
        );
    """)
    db.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def now():
    return datetime.utcnow().isoformat()


def run_submission_tests(task_id: str, code: str) -> tuple[str, bool]:
    """Execute submitted code and evaluate each task example as a boolean expression."""
    task = TASKS[task_id]
    ns: dict = {"__builtins__": __builtins__}
    load_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(load_buf):
            exec(compile(code or "", "<submission>", "exec"), ns, ns)
    except Exception as e:
        return f"Error while loading your code:\n{type(e).__name__}: {e}", False

    sections: list[str] = []
    top_out = load_buf.getvalue().rstrip()
    if top_out:
        sections.append("Output while loading your code (top-level prints):\n" + top_out)

    lines: list[str] = []
    all_passed = True
    for ex in task["examples"]:
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                ok = eval(compile(ex, "<test>", "eval"), ns, ns)
            printed = buf.getvalue().rstrip()
            extra = f"\n      printed: {printed}" if printed else ""
            if ok is True:
                lines.append(f"PASS  {ex}{extra}")
            else:
                lines.append(f"FAIL  {ex}\n      expected True, got {ok!r}{extra}")
                all_passed = False
        except Exception as e:
            lines.append(f"FAIL  {ex}\n      {type(e).__name__}: {e}")
            all_passed = False

    sections.append("Example checks:\n" + "\n".join(lines))
    return "\n\n".join(sections), all_passed


def next_step_url(task_id: str) -> str:
    task = TASKS[task_id]
    if task["has_survey"]:
        return url_for("survey_page", task_id=task_id)
    if task["next"]:
        return url_for("task_page", task_id=task["next"])
    return url_for("final_survey")


def build_system_prompt(task_id: str) -> str | None:
    """Return INVISIBLE_CHARACTER system prompt with task spec, or None for control group."""
    if session.get("study_group") != "A":
        return None
    task = TASKS[task_id]
    problem = task["spec"] + "\n\nExamples:\n" + "\n".join(task["examples"])
    return INVISIBLE_PROMPT_TEMPLATE.replace("[CODE PROBLEM]", problem)


def get_chat_history(task_id: str) -> list[dict]:
    db = get_db()
    rows = db.execute(
        "SELECT role, content FROM chat_messages WHERE session_id=? AND task_id=? ORDER BY id",
        (session["session_id"], task_id),
    ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def save_message(task_id: str, role: str, content: str):
    db = get_db()
    db.execute(
        "INSERT INTO chat_messages (session_id, task_id, role, content, timestamp) VALUES (?,?,?,?,?)",
        (session["session_id"], task_id, role, content, now()),
    )
    db.commit()


def require_session(f):
    from functools import wraps

    @wraps(f)
    def decorated(*args, **kwargs):
        if "session_id" not in session:
            return redirect(url_for("landing"))
        return f(*args, **kwargs)

    return decorated


def require_admin(f):
    from functools import wraps

    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("is_admin"):
            return redirect(url_for("admin_login"))
        return f(*args, **kwargs)

    return decorated


# ---------------------------------------------------------------------------
# Participant routes
# ---------------------------------------------------------------------------

@app.route("/")
def landing():
    return render_template("landing.html")


@app.route("/start", methods=["POST"])
def start():
    participant_id = request.form.get("participant_id", "").strip()
    study_group = request.form.get("study_group", "").strip().upper()
    consent = request.form.get("consent")

    if not participant_id or study_group not in ("A", "B") or not consent:
        return render_template("landing.html", error="Please complete all fields and consent.")

    sid = str(uuid.uuid4())
    session["session_id"] = sid
    session["participant_id"] = participant_id
    session["study_group"] = study_group

    db = get_db()
    db.execute(
        "INSERT INTO participants (session_id, participant_id, study_group, created_at) VALUES (?,?,?,?)",
        (sid, participant_id, study_group, now()),
    )
    db.commit()

    return redirect(url_for("task_page", task_id="warmup"))


@app.route("/study/<task_id>")
@require_session
def task_page(task_id):
    if task_id not in TASKS:
        abort(404)
    task = TASKS[task_id]
    history = get_chat_history(task_id)
    return render_template(
        "task.html",
        task=task,
        history=history,
        group=session["study_group"],
        participant_id=session["participant_id"],
        task_order=TASK_ORDER,
    )


@app.route("/study/<task_id>/submit", methods=["POST"])
@require_session
def submit_task(task_id):
    if task_id not in TASKS:
        abort(404)
    data = request.get_json(silent=True) or {}
    code = (data.get("code") if request.is_json else request.form.get("code", "")) or ""
    db = get_db()
    db.execute(
        "INSERT INTO task_submissions (session_id, task_id, submitted_code, submitted_at) VALUES (?,?,?,?)",
        (session["session_id"], task_id, code, now()),
    )
    db.commit()

    report, passed_all = run_submission_tests(task_id, code)
    print(
        f"\n===== Autocheck {task_id} (participant {session.get('participant_id')}) =====\n"
        f"{report}\n===== end autocheck =====\n",
        flush=True,
    )

    continue_url = next_step_url(task_id) if passed_all else None
    payload = {
        "report": report,
        "passed_all": passed_all,
        "continue_url": continue_url,
    }

    if request.is_json:
        return jsonify(payload)
    if passed_all and continue_url:
        return redirect(continue_url)
    return render_template(
        "task.html",
        task=TASKS[task_id],
        history=get_chat_history(task_id),
        group=session["study_group"],
        participant_id=session["participant_id"],
        task_order=TASK_ORDER,
        submission_feedback=payload,
    )


@app.route("/survey/<task_id>")
@require_session
def survey_page(task_id):
    if task_id not in TASKS or not TASKS[task_id]["has_survey"]:
        abort(404)
    task = TASKS[task_id]
    return render_template("survey.html", task=task, likert_items=LIKERT_ITEMS)


@app.route("/survey/<task_id>/submit", methods=["POST"])
@require_session
def submit_survey(task_id):
    if task_id not in TASKS:
        abort(404)
    answers = {}
    for key, _ in LIKERT_ITEMS:
        answers[key] = request.form.get(f"likert_{key}", "")
    for i, q in enumerate(TASKS[task_id]["comprehension"]):
        answers[f"comprehension_{i}"] = request.form.get(f"comprehension_{i}", "")
    answers["ai_description"] = request.form.get("ai_description", "")

    db = get_db()
    db.execute(
        "INSERT INTO task_surveys (session_id, task_id, answers_json, submitted_at) VALUES (?,?,?,?)",
        (session["session_id"], task_id, json.dumps(answers), now()),
    )
    db.commit()

    next_task = TASKS[task_id]["next"]
    if next_task:
        return redirect(url_for("task_page", task_id=next_task))
    return redirect(url_for("final_survey"))


@app.route("/final")
@require_session
def final_survey():
    return render_template("final_survey.html", likert_items=FINAL_LIKERT, open_questions=FINAL_OPEN)


@app.route("/final/submit", methods=["POST"])
@require_session
def submit_final():
    answers = {}
    for key, _ in FINAL_LIKERT:
        answers[key] = request.form.get(f"likert_{key}", "")
    for key, _ in FINAL_OPEN:
        answers[key] = request.form.get(key, "")

    db = get_db()
    db.execute(
        "INSERT INTO final_surveys (session_id, answers_json, submitted_at) VALUES (?,?,?)",
        (session["session_id"], json.dumps(answers), now()),
    )
    db.commit()
    return redirect(url_for("complete"))


@app.route("/complete")
@require_session
def complete():
    return render_template("complete.html", participant_id=session["participant_id"])


# ---------------------------------------------------------------------------
# Chat API
# ---------------------------------------------------------------------------

@app.route("/api/chat", methods=["POST"])
@require_session
def api_chat():
    data = request.get_json()
    task_id = data.get("task_id")
    user_message = (data.get("message") or "").strip()
    if not task_id or task_id not in TASKS or not user_message:
        return jsonify(error="Invalid request"), 400

    save_message(task_id, "user", user_message)

    history = get_chat_history(task_id)
    messages = []

    system_prompt = build_system_prompt(task_id)
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    messages.extend(history)

    try:
        client = OpenAI()
        completion = client.chat.completions.create(
            model=MODEL,
            messages=messages,
        )
        reply = completion.choices[0].message.content or ""
    except Exception as e:
        reply = f"[Error calling AI: {e}]"

    save_message(task_id, "assistant", reply)
    return jsonify(reply=reply)


@app.route("/api/event", methods=["POST"])
@require_session
def api_event():
    """Log copy/paste events from the browser."""
    data = request.get_json()
    task_id = data.get("task_id", "")
    event_type = data.get("event_type", "")
    content_len = data.get("content_len", 0)
    if task_id not in TASKS or event_type not in ("copy", "paste"):
        return jsonify(ok=False), 400
    db = get_db()
    db.execute(
        "INSERT INTO code_events (session_id, task_id, event_type, content_len, timestamp) VALUES (?,?,?,?,?)",
        (session["session_id"], task_id, event_type, content_len, now()),
    )
    db.commit()
    return jsonify(ok=True)


# ---------------------------------------------------------------------------
# Admin routes
# ---------------------------------------------------------------------------

@app.route("/admin")
def admin_login():
    if session.get("is_admin"):
        return redirect(url_for("admin_dashboard"))
    return render_template("admin_login.html")


@app.route("/admin/login", methods=["POST"])
def admin_login_post():
    if request.form.get("password") == ADMIN_PASSWORD:
        session["is_admin"] = True
        return redirect(url_for("admin_dashboard"))
    return render_template("admin_login.html", error="Incorrect password.")


@app.route("/admin/logout")
def admin_logout():
    session.pop("is_admin", None)
    return redirect(url_for("admin_login"))


@app.route("/admin/dashboard")
@require_admin
def admin_dashboard():
    db = get_db()
    participants = db.execute(
        "SELECT * FROM participants ORDER BY created_at DESC"
    ).fetchall()

    rows = []
    for p in participants:
        sid = p["session_id"]
        submissions = db.execute(
            "SELECT task_id, submitted_code, submitted_at FROM task_submissions WHERE session_id=? ORDER BY submitted_at",
            (sid,),
        ).fetchall()
        surveys = db.execute(
            "SELECT task_id, answers_json FROM task_surveys WHERE session_id=?",
            (sid,),
        ).fetchall()
        final = db.execute(
            "SELECT answers_json FROM final_surveys WHERE session_id=?",
            (sid,),
        ).fetchone()
        events = db.execute(
            "SELECT task_id, event_type, COUNT(*) as cnt FROM code_events WHERE session_id=? GROUP BY task_id, event_type",
            (sid,),
        ).fetchall()
        rows.append(
            dict(
                p,
                submissions=[dict(s) for s in submissions],
                surveys={s["task_id"]: json.loads(s["answers_json"]) for s in surveys},
                final=json.loads(final["answers_json"]) if final else None,
                events=[dict(e) for e in events],
            )
        )

    return render_template(
        "admin.html",
        rows=rows,
        tasks=TASKS,
        task_order=TASK_ORDER,
        likert_items=LIKERT_ITEMS,
        final_likert=FINAL_LIKERT,
        final_open=FINAL_OPEN,
    )


@app.route("/admin/participant/<session_id>")
@require_admin
def admin_participant(session_id):
    db = get_db()
    p = db.execute(
        "SELECT * FROM participants WHERE session_id=?", (session_id,)
    ).fetchone()
    if not p:
        abort(404)

    chat_by_task = {}
    for task_id in TASK_ORDER:
        msgs = db.execute(
            "SELECT role, content, timestamp FROM chat_messages WHERE session_id=? AND task_id=? ORDER BY id",
            (session_id, task_id),
        ).fetchall()
        chat_by_task[task_id] = [dict(m) for m in msgs]

    submissions = {
        row["task_id"]: dict(row)
        for row in db.execute(
            "SELECT task_id, submitted_code, submitted_at FROM task_submissions WHERE session_id=?",
            (session_id,),
        ).fetchall()
    }
    surveys = {
        row["task_id"]: json.loads(row["answers_json"])
        for row in db.execute(
            "SELECT task_id, answers_json FROM task_surveys WHERE session_id=?",
            (session_id,),
        ).fetchall()
    }
    final_row = db.execute(
        "SELECT answers_json FROM final_surveys WHERE session_id=?", (session_id,)
    ).fetchone()
    final = json.loads(final_row["answers_json"]) if final_row else None

    events = db.execute(
        "SELECT task_id, event_type, content_len, timestamp FROM code_events WHERE session_id=? ORDER BY id",
        (session_id,),
    ).fetchall()

    return render_template(
        "admin_participant.html",
        p=dict(p),
        tasks=TASKS,
        task_order=TASK_ORDER,
        chat_by_task=chat_by_task,
        submissions=submissions,
        surveys=surveys,
        final=final,
        events=[dict(e) for e in events],
        likert_items=LIKERT_ITEMS,
        final_likert=FINAL_LIKERT,
        final_open=FINAL_OPEN,
    )


@app.route("/admin/export/csv")
@require_admin
def admin_export_csv():
    db = get_db()
    participants = db.execute("SELECT * FROM participants ORDER BY created_at").fetchall()

    output = io.StringIO()
    writer = csv.writer(output)

    header = [
        "session_id", "participant_id", "group", "created_at",
        # per-task code events
        "warmup_copy", "warmup_paste",
        "task1_copy", "task1_paste",
        "task2_copy", "task2_paste",
        # per-task code submitted
        "warmup_code_len", "task1_code_len", "task2_code_len",
        # task surveys
    ]
    for task_id in ["task1", "task2"]:
        for key, _ in LIKERT_ITEMS:
            header.append(f"{task_id}_{key}")
        for i in range(len(TASKS[task_id]["comprehension"])):
            header.append(f"{task_id}_comprehension_{i}")
        header.append(f"{task_id}_ai_description")
    # final survey
    for key, _ in FINAL_LIKERT:
        header.append(f"final_{key}")
    for key, _ in FINAL_OPEN:
        header.append(f"final_{key}")

    writer.writerow(header)

    for p in participants:
        sid = p["session_id"]

        # Code events
        event_counts: dict[tuple, int] = {}
        for row in db.execute(
            "SELECT task_id, event_type, COUNT(*) as cnt FROM code_events WHERE session_id=? GROUP BY task_id, event_type",
            (sid,),
        ).fetchall():
            event_counts[(row["task_id"], row["event_type"])] = row["cnt"]

        # Submissions
        sub_lens = {}
        for row in db.execute(
            "SELECT task_id, submitted_code FROM task_submissions WHERE session_id=?", (sid,)
        ).fetchall():
            sub_lens[row["task_id"]] = len(row["submitted_code"] or "")

        # Task surveys
        task_survey_data: dict[str, dict] = {}
        for row in db.execute(
            "SELECT task_id, answers_json FROM task_surveys WHERE session_id=?", (sid,)
        ).fetchall():
            task_survey_data[row["task_id"]] = json.loads(row["answers_json"])

        # Final survey
        final_row = db.execute(
            "SELECT answers_json FROM final_surveys WHERE session_id=?", (sid,)
        ).fetchone()
        final = json.loads(final_row["answers_json"]) if final_row else {}

        row_data = [
            sid,
            p["participant_id"],
            p["study_group"],
            p["created_at"],
            event_counts.get(("warmup", "copy"), 0),
            event_counts.get(("warmup", "paste"), 0),
            event_counts.get(("task1", "copy"), 0),
            event_counts.get(("task1", "paste"), 0),
            event_counts.get(("task2", "copy"), 0),
            event_counts.get(("task2", "paste"), 0),
            sub_lens.get("warmup", ""),
            sub_lens.get("task1", ""),
            sub_lens.get("task2", ""),
        ]
        for task_id in ["task1", "task2"]:
            td = task_survey_data.get(task_id, {})
            for key, _ in LIKERT_ITEMS:
                row_data.append(td.get(key, ""))
            for i in range(len(TASKS[task_id]["comprehension"])):
                row_data.append(td.get(f"comprehension_{i}", ""))
            row_data.append(td.get("ai_description", ""))
        for key, _ in FINAL_LIKERT:
            row_data.append(final.get(key, ""))
        for key, _ in FINAL_OPEN:
            row_data.append(final.get(key, ""))

        writer.writerow(row_data)

    output.seek(0)
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=study_results.csv"},
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    init_db()
    port = int(os.environ.get("PORT", 5050))
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    app.run(debug=True, host=host, port=port)
