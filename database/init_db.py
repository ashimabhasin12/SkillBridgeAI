
import sqlite3
import pandas as pd
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datasets" / "processed"
DB_PATH = ROOT / "database" / "skillbridge.db"

conn = sqlite3.connect(DB_PATH)

print("INITIALIZING SKILLBRIDGE DATABASE")

# Import processed datasets

datasets = {
    "employer_jobs.csv": "employer_jobs",
    "student_profiles.csv": "student_profiles",
    "skills_en.csv": "esco_skills",
    "occupations_en.csv": "esco_occupations",
    "occupationSkillRelations_en.csv": "occupation_skill_relations",
    "skillSkillRelations_en.csv": "skill_relations"
}

for file in DATA.glob("*oasis*.csv"):
    table = re.sub(r"[^a-zA-Z0-9_]", "_", file.stem)
    datasets[file.name] = table

for filename, table_name in datasets.items():

    path = DATA / filename

    if not path.exists():
        print(f"Missing: {filename}")
        continue

    df = pd.read_csv(path, low_memory=False)

    df.to_sql(
        table_name,
        conn,
        if_exists="replace",
        index=False
    )

    print(f"Imported {table_name}: {len(df)} records")


# Application tables

conn.executescript("""

CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'student',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS resumes (
    resume_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    filename TEXT,
    extracted_text TEXT,
    uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS university_courses (
    course_id INTEGER PRIMARY KEY AUTOINCREMENT,
    course_code TEXT UNIQUE NOT NULL,
    course_name TEXT NOT NULL,
    description TEXT,
    competencies TEXT
);

CREATE TABLE IF NOT EXISTS completed_courses (
    user_id INTEGER NOT NULL,
    course_id INTEGER NOT NULL,
    PRIMARY KEY (user_id, course_id),
    FOREIGN KEY (user_id) REFERENCES users(user_id),
    FOREIGN KEY (course_id) REFERENCES university_courses(course_id)
);

CREATE TABLE IF NOT EXISTS user_skills (
    skill_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    skill_name TEXT NOT NULL,
    proficiency REAL,
    evidence_source TEXT,
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS skill_gap_reports (
    report_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    target_role TEXT NOT NULL,
    match_score REAL,
    matched_skills TEXT,
    missing_skills TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS recommendations (
    recommendation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    skill_name TEXT,
    recommendation TEXT,
    priority TEXT,
    status TEXT DEFAULT 'pending',
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS assessments (
    assessment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    skill_name TEXT,
    score REAL,
    assessment_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS research_results (
    experiment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_name TEXT,
    model_name TEXT,
    precision_score REAL,
    recall_score REAL,
    f1_score REAL,
    accuracy REAL,
    execution_time REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

""")

conn.commit()

print("\nDATABASE TABLES")
print("=" * 50)

tables = conn.execute(
    "SELECT name FROM sqlite_master WHERE type='table'"
).fetchall()

for table in tables:
    print(table[0])

conn.close()

print("\nDATABASE CREATED SUCCESSFULLY")
print(f"Location: {DB_PATH}")
