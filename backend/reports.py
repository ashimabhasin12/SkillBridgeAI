
import sqlite3
import json

from pathlib import Path
from contextlib import closing

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from backend.auth import get_current_user


ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "skillbridge.db"

router = APIRouter(
    prefix="/api/reports",
    tags=["Student Reports"]
)


def get_connection():

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


def initialize_reports():

    with closing(get_connection()) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS saved_reports (
                report_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                occupation_name TEXT NOT NULL,
                resume_score REAL,
                combined_score REAL,
                report_json TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id)
                    REFERENCES users(user_id)
            )
        """)

        conn.commit()


initialize_reports()


class ReportRequest(BaseModel):

    report: dict
    recommendations: list
    roadmap: dict
    total_learning_weeks: int
    total_recommendations: int


@router.post("/save")
def save_report(
    request: ReportRequest,
    user: dict = Depends(get_current_user)
):

    report = request.report

    # Avoid storing raw resume text.
    payload = request.model_dump()

    payload["report"] = {
        key: report[key]
        for key in [
            "occupation_uri",
            "analysis_method",
            "occupation_name",
            "total_required_skills",
            "resume_match_score",
            "combined_coverage_score",
            "matched_skills",
            "academic_only_skills",
            "missing_skills",
            "courses"
        ]
        if key in report
    }

    with closing(get_connection()) as conn:

        cursor = conn.execute("""
            INSERT INTO saved_reports (
                user_id,
                occupation_name,
                resume_score,
                combined_score,
                report_json
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            user["user_id"],
            report.get("occupation_name", "Unknown"),
            report.get("resume_match_score", 0),
            report.get("combined_coverage_score", 0),
            json.dumps(payload, ensure_ascii=False)
        ))

        conn.commit()

        report_id = cursor.lastrowid

    return {
        "message": "Report saved successfully",
        "report_id": report_id
    }


@router.get("/history")
def report_history(
    user: dict = Depends(get_current_user)
):

    with closing(get_connection()) as conn:

        rows = conn.execute("""
            SELECT
                report_id,
                occupation_name,
                resume_score,
                combined_score,
                created_at
            FROM saved_reports
            WHERE user_id = ?
            ORDER BY report_id DESC
        """, (user["user_id"],)).fetchall()

    return [dict(row) for row in rows]


@router.get("/{report_id}")
def get_report(
    report_id: int,
    user: dict = Depends(get_current_user)
):

    with closing(get_connection()) as conn:

        row = conn.execute("""
            SELECT report_json
            FROM saved_reports
            WHERE report_id = ?
            AND user_id = ?
        """, (
            report_id,
            user["user_id"]
        )).fetchone()

    if row is None:

        raise HTTPException(
            status_code=404,
            detail="Report not found."
        )

    return json.loads(row["report_json"])


@router.delete("/{report_id}")
def delete_report(
    report_id: int,
    user: dict = Depends(get_current_user)
):

    with closing(get_connection()) as conn:

        cursor = conn.execute("""
            DELETE FROM saved_reports
            WHERE report_id = ?
            AND user_id = ?
        """, (
            report_id,
            user["user_id"]
        ))

        conn.commit()

        if cursor.rowcount == 0:

            raise HTTPException(
                status_code=404,
                detail="Report not found."
            )

    return {
        "message": "Report deleted successfully"
    }
