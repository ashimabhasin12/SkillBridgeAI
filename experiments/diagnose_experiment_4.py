
import sqlite3
import re
import pandas as pd

from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent

DB_PATH = ROOT / "database" / "skillbridge.db"

OUTPUT = ROOT / "results" / "version_2"

OUTPUT.mkdir(parents=True, exist_ok=True)

with sqlite3.connect(DB_PATH) as conn:

    students = pd.read_sql_query("""
        SELECT technical_skills,
               programming_languages,
               soft_skills,
               job_role_aspiration
        FROM student_profiles
    """, conn).fillna("")

    esco = pd.read_sql_query("""
        SELECT conceptUri,
               preferredLabel,
               altLabels,
               description
        FROM esco_skills
    """, conn).fillna("")


print("=" * 65)
print("EXPERIMENT 4 - DATASET DIAGNOSTICS")
print("=" * 65)

fields = [
    "technical_skills",
    "programming_languages",
    "soft_skills"
]

all_phrases = set()

records = []

for field in fields:

    counts = Counter()

    for value in students[field]:

        phrases = re.split(
            r"[,;\n]+", str(value)
        )

        for phrase in phrases:

            phrase = phrase.strip()

            if phrase:

                counts[phrase] += 1

                all_phrases.add(phrase)

    print("\nFIELD:", field)

    print("Unique phrases:", len(counts))

    for phrase, count in counts.most_common():

        print(repr(phrase), ":", count)

        records.append({
            "field": field,
            "phrase": phrase,
            "frequency": count
        })


pd.DataFrame(records).to_csv(
    OUTPUT / "student_vocabulary_diagnostic.csv",
    index=False
)


print("\nTOTAL UNIQUE STUDENT PHRASES:",
      len(all_phrases))


# Investigate ESCO preferred labels and aliases.

mapping_records = []

for phrase in sorted(all_phrases):

    print("\n" + "-" * 60)
    print("STUDENT PHRASE:", repr(phrase))

    normalized = phrase.casefold().strip()

    exact = esco[
        esco["preferredLabel"]
        .str.casefold()
        .str.strip()
        .eq(normalized)
    ]

    alias_matches = esco[
        esco["altLabels"].apply(
            lambda value: normalized in {
                item.casefold().strip()
                for item in str(value).splitlines()
            }
        )
    ]

    partial = esco[
        esco["preferredLabel"]
        .str.contains(
            phrase,
            case=False,
            regex=False,
            na=False
        )
    ]

    print("Exact preferred labels:", len(exact))
    print("Exact aliases:", len(alias_matches))
    print("Partial label candidates:", len(partial))

    for _, row in partial.head(10).iterrows():

        print(" -", row["preferredLabel"])

    candidates = pd.concat([
        exact.assign(match_type="Exact label"),
        alias_matches.assign(match_type="Exact alias"),
        partial.assign(match_type="Partial candidate")
    ]).drop_duplicates(
        subset=["conceptUri", "match_type"]
    )

    if candidates.empty:

        mapping_records.append({
            "student_phrase": phrase,
            "esco_uri": "",
            "esco_label": "",
            "description": "",
            "match_type": "Unresolved",
            "review_decision": "Pending"
        })

    else:

        for _, row in candidates.iterrows():

            mapping_records.append({
                "student_phrase": phrase,
                "esco_uri": row["conceptUri"],
                "esco_label": row["preferredLabel"],
                "description": row["description"],
                "match_type": row["match_type"],
                "review_decision": "Pending"
            })


pd.DataFrame(mapping_records).to_csv(
    OUTPUT / "esco_mapping_review.csv",
    index=False
)


print("\nCAREER ASPIRATION DISTRIBUTION")

print(
    students["job_role_aspiration"].value_counts()
)

print("\nDiagnostic files saved to:", OUTPUT)

print("\nDATASET DIAGNOSTICS COMPLETE")
