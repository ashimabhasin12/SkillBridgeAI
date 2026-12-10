
import sqlite3
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DB_PATH = ROOT / "database" / "skillbridge.db"

CSV_PATH = (
    ROOT / "datasets" / "processed" / "canada"
    / "canadian_competency_demand.csv"
)

TABLE_NAME = "canadian_competency_demand"


def main():

    print("=" * 60)
    print("CANADIAN COMPETENCY DATABASE INTEGRATION")
    print("=" * 60)

    if not DB_PATH.exists():
        raise FileNotFoundError(DB_PATH)

    if not CSV_PATH.exists():
        raise FileNotFoundError(CSV_PATH)

    df = pd.read_csv(CSV_PATH)

    required_columns = [
        "competency",
        "normalized_competency",
        "job_postings",
        "median_salary",
        "category",
        "source",
        "source_file",
        "reporting_days",
        "snapshot_date",
        "occupation_group",
        "filter_status"
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[required_columns].copy()

    if df["job_postings"].isna().any():
        raise ValueError("Missing job posting counts")

    df["occupation_group"] = (
        df["occupation_group"].astype(str)
    )

    print(f"\nRecords loaded: {len(df)}")

    with sqlite3.connect(DB_PATH) as conn:

        df.to_sql(
            TABLE_NAME,
            conn,
            if_exists="replace",
            index=False
        )

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_canada_skill
            ON canadian_competency_demand(
                normalized_competency
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_canada_category
            ON canadian_competency_demand(category)
        """)

        conn.commit()

        summary = pd.read_sql_query("""
            SELECT
                category,
                COUNT(*) AS records,
                MAX(job_postings) AS highest_demand
            FROM canadian_competency_demand
            GROUP BY category
        """, conn)

        top_skills = pd.read_sql_query("""
            SELECT
                competency,
                category,
                job_postings,
                median_salary
            FROM canadian_competency_demand
            WHERE category != 'Certification'
            ORDER BY job_postings DESC
            LIMIT 10
        """, conn)

        total = conn.execute("""
            SELECT COUNT(*)
            FROM canadian_competency_demand
        """).fetchone()[0]

        unique = conn.execute("""
            SELECT COUNT(DISTINCT normalized_competency)
            FROM canadian_competency_demand
        """).fetchone()[0]

        print("\nDATABASE SUMMARY")
        print(summary.to_string(index=False))

        print("\nTOP DEMANDED COMPETENCY RECORDS")
        print(top_skills.to_string(index=False))

        print(f"\nTotal database records: {total}")
        print(f"Unique normalized competencies: {unique}")

    print("\nDatabase:", DB_PATH)
    print("Table:", TABLE_NAME)
    print("\nCANADIAN DATA IMPORT COMPLETE")


if __name__ == "__main__":
    main()
