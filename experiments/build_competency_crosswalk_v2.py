
import sqlite3
import re
import unicodedata
import pandas as pd

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent

DB = ROOT / "database" / "skillbridge.db"

OUTPUT = ROOT / "results" / "version_2"

OUTPUT.mkdir(parents=True, exist_ok=True)


def normalize(value):

    value = unicodedata.normalize(
        "NFKC", str(value)
    ).casefold()

    return re.sub(r"\s+", " ", value).strip()


print("=" * 65)
print("EXPERIMENT 4 - CONTROLLED COMPETENCY CROSSWALK")
print("=" * 65)


students = pd.read_csv(
    OUTPUT / "experiment_4_v2_students.csv"
)

vocabulary = pd.read_csv(
    OUTPUT / "student_vocabulary_diagnostic.csv"
)

phrases = sorted(
    vocabulary["phrase"].unique()
)

roles = students[
    [
        "target_role",
        "esco_occupation",
        "occupation_uri"
    ]
].drop_duplicates()


with sqlite3.connect(DB) as conn:

    required = pd.read_sql_query("""
        SELECT
            r.occupationUri AS occupation_uri,
            r.skillUri AS skill_uri,
            r.relationType AS importance,
            s.preferredLabel AS skill,
            s.altLabels,
            s.description
        FROM occupation_skill_relations r
        JOIN esco_skills s
        ON r.skillUri = s.conceptUri
    """, conn).fillna("")


required = required[
    required["occupation_uri"].isin(
        roles["occupation_uri"]
    )
].copy()


records = []

all_requirements = []


for role in roles.itertuples(index=False):

    print("\nOccupation:", role.esco_occupation)

    skills = required[
        required["occupation_uri"]
        == role.occupation_uri
    ].drop_duplicates(
        subset=["skill_uri"]
    ).reset_index(drop=True)

    if skills.empty:

        raise RuntimeError(
            f"No requirements for {role.target_role}"
        )

    documents = (
        skills["skill"]
        + " "
        + skills["altLabels"]
        + " "
        + skills["description"]
    ).tolist()

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5)
    )

    matrix = vectorizer.fit_transform(
        documents
    )

    scores = (
        vectorizer.transform(phrases)
        @ matrix.T
    ).toarray()


    for i, phrase in enumerate(phrases):

        normalized = normalize(phrase)

        exact_indices = set()

        for j, row in skills.iterrows():

            names = [
                normalize(row["skill"])
            ]

            names.extend(
                normalize(alias)
                for alias in
                row["altLabels"].splitlines()
            )

            if normalized in names:

                exact_indices.add(j)

        ranked = scores[i].argsort()[::-1]

        candidates = set(exact_indices)

        candidates.update(
            int(j)
            for j in ranked[:5]
            if scores[i][j] > 0
        )

        for j in sorted(
            candidates,
            key=lambda j: (
                j not in exact_indices,
                -scores[i][j]
            )
        ):

            row = skills.iloc[j]

            records.append({

                "student_phrase": phrase,

                "target_role": role.target_role,

                "occupation_uri":
                    role.occupation_uri,

                "esco_uri": row["skill_uri"],

                "esco_label": row["skill"],

                "importance": row["importance"],

                "description": row["description"],

                "alternative_labels":
                    row["altLabels"],

                "candidate_method":
                    "Exact label or alias"
                    if j in exact_indices
                    else "Character similarity",

                "similarity_score":
                    round(float(scores[i][j]), 4),

                "review_decision": "Pending",

                "review_reason": ""
            })


    for row in skills.to_dict("records"):

        all_requirements.append({

            "target_role": role.target_role,

            "esco_occupation":
                role.esco_occupation,

            **row
        })

    print("Required competencies:", len(skills))


crosswalk = pd.DataFrame(records)

crosswalk.to_csv(

    OUTPUT / "competency_crosswalk_v2_review.csv",

    index=False
)

pd.DataFrame(all_requirements).to_csv(

    OUTPUT / "occupation_competency_review.csv",

    index=False
)


print("\n" + "=" * 65)

print("Unique student phrases:", len(phrases))

print("Occupations:", len(roles))

print("Candidate mappings:", len(crosswalk))

print(
    "Exact candidates:",
    sum(
        crosswalk["candidate_method"]
        == "Exact label or alias"
    )
)

print("Approved mappings: 0")

print("Independent review required: True")

print("\nFiles saved to:", OUTPUT)

print("CROSSWALK CANDIDATE GENERATION COMPLETE")
