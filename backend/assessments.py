
import sqlite3

from pathlib import Path
from contextlib import closing

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from backend.auth import get_current_user

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "skillbridge.db"

router = APIRouter(
    prefix="/api/assessments",
    tags=["Competency Assessments"]
)


QUESTION_BANK = {
    "Python": [
        {
            "question": "Which Python data type is mutable?",
            "options": ["Tuple", "List", "String", "Integer"],
            "answer": 1
        },
        {
            "question": "What does len([1, 2, 3]) return?",
            "options": ["2", "3", "4", "None"],
            "answer": 1
        },
        {
            "question": "Which keyword defines a function?",
            "options": ["function", "define", "def", "func"],
            "answer": 2
        },
        {
            "question": "Which structure stores key-value pairs?",
            "options": ["List", "Set", "Tuple", "Dictionary"],
            "answer": 3
        },
        {
            "question": "What handles exceptions in Python?",
            "options": ["try-except", "if-else", "for", "while"],
            "answer": 0
        }
    ],

    "JavaScript": [
        {
            "question": "Which keyword declares a block-scoped variable?",
            "options": ["var", "let", "define", "int"],
            "answer": 1
        },
        {
            "question": "Which operator performs strict equality?",
            "options": ["=", "==", "===", "!="],
            "answer": 2
        },
        {
            "question": "Which method converts JSON text into an object?",
            "options": [
                "JSON.stringify()",
                "JSON.parse()",
                "JSON.convert()",
                "JSON.read()"
            ],
            "answer": 1
        },
        {
            "question": "Which method commonly makes HTTP requests?",
            "options": ["fetch()", "print()", "scan()", "read()"],
            "answer": 0
        },
        {
            "question": "Which keyword waits for a Promise?",
            "options": ["pause", "stop", "await", "delay"],
            "answer": 2
        }
    ],

    "SQL": [
        {
            "question": "Which command retrieves records?",
            "options": ["INSERT", "DELETE", "SELECT", "UPDATE"],
            "answer": 2
        },
        {
            "question": "Which clause filters individual rows?",
            "options": ["ORDER BY", "WHERE", "GROUP BY", "JOIN"],
            "answer": 1
        },
        {
            "question": "What uniquely identifies a database row?",
            "options": [
                "Primary key",
                "Foreign key",
                "Table name",
                "View"
            ],
            "answer": 0
        },
        {
            "question": "Which operation combines related tables?",
            "options": ["DROP", "DELETE", "JOIN", "CREATE"],
            "answer": 2
        },
        {
            "question": "Which function counts records?",
            "options": ["SUM()", "COUNT()", "AVG()", "MAX()"],
            "answer": 1
        }
    ],

    "Web Development": [
        {
            "question": "Which language defines webpage structure?",
            "options": ["CSS", "HTML", "SQL", "Python"],
            "answer": 1
        },
        {
            "question": "Which language controls webpage styling?",
            "options": ["HTML", "SQL", "CSS", "JSON"],
            "answer": 2
        },
        {
            "question": "Which HTTP method commonly retrieves data?",
            "options": ["POST", "DELETE", "PUT", "GET"],
            "answer": 3
        },
        {
            "question": "What does HTTP status 404 indicate?",
            "options": [
                "Success",
                "Not Found",
                "Unauthorized",
                "Server Error"
            ],
            "answer": 1
        },
        {
            "question": "Which technology makes webpages interactive?",
            "options": ["JavaScript", "SQL", "XML", "CSV"],
            "answer": 0
        }
    ],

    "Git": [
        {
            "question": "Which command initializes a Git repository?",
            "options": [
                "git start",
                "git init",
                "git create",
                "git open"
            ],
            "answer": 1
        },
        {
            "question": "Which command stages changes?",
            "options": [
                "git push",
                "git clone",
                "git add",
                "git pull"
            ],
            "answer": 2
        },
        {
            "question": "Which command records staged changes?",
            "options": [
                "git commit",
                "git fetch",
                "git status",
                "git log"
            ],
            "answer": 0
        },
        {
            "question": "Which command displays repository status?",
            "options": [
                "git showall",
                "git check",
                "git inspect",
                "git status"
            ],
            "answer": 3
        },
        {
            "question": "Which command copies an existing repository?",
            "options": [
                "git copy",
                "git clone",
                "git move",
                "git save"
            ],
            "answer": 1
        }
    ]
}


def get_connection():

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


def initialize():

    with closing(get_connection()) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS competency_attempts (
                attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                skill_name TEXT NOT NULL,
                correct_answers INTEGER NOT NULL,
                total_questions INTEGER NOT NULL,
                score REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(user_id)
            )
        """)

        conn.commit()


initialize()


class AssessmentSubmission(BaseModel):

    skill: str
    answers: list[int]


@router.get("/skills")
def available_skills(
    user: dict = Depends(get_current_user)
):

    return [
        {
            "skill": skill,
            "questions": len(questions)
        }
        for skill, questions in QUESTION_BANK.items()
    ]


@router.get("/quiz")
def get_quiz(
    skill: str,
    user: dict = Depends(get_current_user)
):

    if skill not in QUESTION_BANK:

        raise HTTPException(
            status_code=404,
            detail="Assessment unavailable."
        )

    questions = QUESTION_BANK[skill]

    return {
        "skill": skill,
        "questions": [
            {
                "question_id": index,
                "question": item["question"],
                "options": item["options"]
            }
            for index, item in enumerate(questions)
        ]
    }


@router.post("/submit")
def submit_assessment(
    request: AssessmentSubmission,
    user: dict = Depends(get_current_user)
):

    questions = QUESTION_BANK.get(request.skill)

    if questions is None:

        raise HTTPException(
            status_code=404,
            detail="Assessment unavailable."
        )

    if len(request.answers) != len(questions):

        raise HTTPException(
            status_code=400,
            detail="Answer every question."
        )

    correct = 0
    feedback = []

    for index, item in enumerate(questions):

        answer = request.answers[index]

        if answer < 0 or answer >= len(item["options"]):

            raise HTTPException(
                status_code=400,
                detail="Invalid answer."
            )

        is_correct = answer == item["answer"]

        if is_correct:
            correct += 1

        feedback.append({
            "question": item["question"],
            "correct": is_correct,
            "correct_answer":
                item["options"][item["answer"]]
        })

    score = round(
        correct / len(questions) * 100, 2
    )

    with closing(get_connection()) as conn:

        conn.execute("""
            INSERT INTO competency_attempts (
                user_id,
                skill_name,
                correct_answers,
                total_questions,
                score
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            user["user_id"],
            request.skill,
            correct,
            len(questions),
            score
        ))

        conn.commit()

    return {
        "skill": request.skill,
        "score": score,
        "correct_answers": correct,
        "total_questions": len(questions),
        "feedback": feedback
    }


@router.get("/history")
def assessment_history(
    user: dict = Depends(get_current_user)
):

    with closing(get_connection()) as conn:

        rows = conn.execute("""
            SELECT *
            FROM competency_attempts
            WHERE user_id = ?
            ORDER BY attempt_id DESC
        """, (user["user_id"],)).fetchall()

    return [dict(row) for row in rows]
