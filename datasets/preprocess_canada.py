
import pandas as pd
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "datasets" / "raw" / "canada"
OUTPUT_DIR = ROOT / "datasets" / "processed" / "canada"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "canada_hard_skills.csv": "Hard Skill",
    "canada_software_skills.csv": "Software Skill",
    "canada_soft_skills.csv": "Socio-Emotional Skill",
    "canada_certifications.csv": "Certification"
}


def normalize_skill(name):
    name = str(name).strip().casefold()
    name = re.sub(r"\s+", " ", name)
    return name


def clean_numeric(series):
    return pd.to_numeric(
        series.astype(str).str.replace(
            r"[$,]", "", regex=True
        ),
        errors="coerce"
    )


def preprocess_file(filename, category):

    path = RAW_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path, encoding="utf-8-sig")

    print(f"\nProcessing: {filename}")
    print(f"Original records: {len(df)}")

    df = df.rename(columns={
        df.columns[0]: "competency",
        "Latest 365 Days Unique Postings": "job_postings",
        "Median Salary": "median_salary"
    })

    df = df[
        ["competency", "job_postings", "median_salary"]
    ].copy()

    df = df.dropna(subset=["competency"])

    df["competency"] = df["competency"].str.strip()

    df = df[df["competency"] != ""].copy()

    df["normalized_competency"] = (
        df["competency"].apply(normalize_skill)
    )

    df["job_postings"] = clean_numeric(
        df["job_postings"]
    )

    df["median_salary"] = clean_numeric(
        df["median_salary"]
    )

    if df["job_postings"].isna().any():
        raise ValueError(
            f"Invalid posting counts in {filename}"
        )

    if (df["job_postings"] < 0).any():
        raise ValueError(
            f"Negative posting counts in {filename}"
        )

    df["job_postings"] = df["job_postings"].astype(int)

    df["category"] = category
    df["source"] = "LMIC Canadian Job Trends Dashboard"
    df["source_file"] = filename
    df["reporting_days"] = 365
    df["snapshot_date"] = "2026-12-07"
    df["occupation_group"] = "2123"
    df["filter_status"] = "Pending confirmation"

    df = df.drop_duplicates()

    df = df.sort_values(
        "job_postings", ascending=False
    )

    print(f"Processed records: {len(df)}")

    return df


def main():

    print("=" * 60)
    print("CANADIAN LABOUR MARKET DATA PREPROCESSING")
    print("=" * 60)

    frames = []

    for filename, category in FILES.items():

        df = preprocess_file(filename, category)

        frames.append(df)

    combined = pd.concat(
        frames,
        ignore_index=True
    )

    combined.to_csv(
        OUTPUT_DIR / "canadian_competency_demand.csv",
        index=False,
        encoding="utf-8"
    )

    summary = combined.groupby("category").agg(
        records=("competency", "count"),
        highest_posting_count=("job_postings", "max"),
        mean_posting_count=("job_postings", "mean")
    ).reset_index()

    summary.to_csv(
        OUTPUT_DIR / "canadian_data_summary.csv",
        index=False
    )

    overlaps = combined[
        combined.duplicated(
            subset=["normalized_competency"],
            keep=False
        )
    ].sort_values("normalized_competency")

    overlaps.to_csv(
        OUTPUT_DIR / "canadian_overlapping_skills.csv",
        index=False
    )

    print("\nDATASET SUMMARY")
    print(summary.to_string(index=False))

    print(f"\nTotal records: {len(combined)}")

    print(
        "Unique normalized competencies:",
        combined["normalized_competency"].nunique()
    )

    print(f"Overlapping records: {len(overlaps)}")

    print("\nOutput directory:", OUTPUT_DIR)

    print("\nCANADIAN PREPROCESSING COMPLETE")


if __name__ == "__main__":
    main()
