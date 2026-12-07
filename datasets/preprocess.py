
from pathlib import Path
import pandas as pd
import zipfile
import json
import shutil

BASE = Path(__file__).resolve().parent
RAW = BASE / "raw"
PROCESSED = BASE / "processed"

PROCESSED.mkdir(parents=True, exist_ok=True)

summary = {}


def clean_dataframe(df):
    df = df.dropna(how="all").copy()

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].map(
            lambda x: x.strip() if isinstance(x, str) else x
        )

    return df.drop_duplicates()


def save_dataset(df, filename):
    df = clean_dataframe(df)

    df.to_csv(
        PROCESSED / filename,
        index=False,
        encoding="utf-8"
    )

    summary[filename] = len(df)

    print(f"Saved {filename}: {len(df)} records")


print("SKILLBRIDGE AI - DATA PREPROCESSING")


# 1. Employer dataset

print("\nProcessing employer dataset...")

jobs = pd.read_excel(
    RAW / "Dataset_Web Developer.xlsx"
)

jobs = jobs.rename(columns={
    "Job_Adv": "job_advertisement",
    "Job_Title": "job_title",
    "Required Skills": "required_skills"
})

jobs = jobs.dropna(subset=["job_title"])

save_dataset(jobs, "employer_jobs.csv")


# 2. Student dataset

print("\nProcessing student dataset...")

student_file = next(
    RAW.glob("Final_Updated_DMA_DATASET*.xlsx")
)

students = pd.read_excel(student_file)

# Keep only necessary structured fields.
# Exclude names, emails and unnecessary free text.

allowed_columns = [
    "year",
    "current_course",
    "technical_skills",
    "programming_languages",
    "rating",
    "soft_skills",
    "rating.1",
    "job_role_aspiration",
    "preferred_learning_method"
]

students = students[allowed_columns].copy()

students = students.rename(columns={
    "rating": "technical_skill_rating",
    "rating.1": "soft_skill_rating"
})

students = clean_dataframe(students)

students.insert(
    0,
    "student_id",
    range(1, len(students) + 1)
)

save_dataset(students, "student_profiles.csv")


# 3. Canadian OaSIS datasets

print("\nProcessing Canadian OaSIS...")

for file in sorted(RAW.glob("*oasis*.csv")):

    df = pd.read_csv(
        file,
        sep=None,
        engine="python",
        encoding="utf-8-sig",
        dtype=str
    )

    save_dataset(df, file.name)


# 4. ESCO knowledge base

print("\nProcessing ESCO knowledge base...")

esco_file = next(RAW.glob("ESCO dataset*.zip"))

esco_files = [
    "skills_en.csv",
    "occupations_en.csv",
    "occupationSkillRelations_en.csv",
    "skillSkillRelations_en.csv"
]

with zipfile.ZipFile(esco_file) as archive:

    for filename in esco_files:

        with archive.open(filename) as source:
            df = pd.read_csv(
                source,
                dtype=str,
                low_memory=False
            )

        save_dataset(df, filename)


# 5. SkillSpan research dataset

print("\nPreparing SkillSpan...")

skillspan_dir = PROCESSED / "skillspan"
skillspan_dir.mkdir(exist_ok=True)

with zipfile.ZipFile(
    RAW / "SkillSpan-main.zip"
) as archive:

    for name in archive.namelist():

        if "/data/json/" in name and name.endswith(".json"):

            destination = skillspan_dir / Path(name).name

            with archive.open(name) as source:
                with destination.open("wb") as target:
                    shutil.copyfileobj(source, target)

            print("Saved:", destination.name)


# 6. ESCO research benchmark

print("\nPreparing ESCO benchmark...")

benchmark_dir = PROCESSED / "esco_benchmark"
benchmark_dir.mkdir(exist_ok=True)

with zipfile.ZipFile(
    RAW / "Skill-Extraction-benchmark-main.zip"
) as archive:

    for name in archive.namelist():

        if "/data/" in name and name.endswith((".csv", ".json")):

            destination = benchmark_dir / Path(name).name

            with archive.open(name) as source:
                with destination.open("wb") as target:
                    shutil.copyfileobj(source, target)

            print("Saved:", destination.name)


# 7. Save preprocessing summary

with open(
    PROCESSED / "preprocessing_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(summary, file, indent=4)


print("\n" + "=" * 60)
print("PREPROCESSING COMPLETE")
print("=" * 60)

for name, count in summary.items():
    print(f"{name}: {count} records")

print("\nAll processed datasets saved successfully.")
