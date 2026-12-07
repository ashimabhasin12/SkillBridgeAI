
import sys
import json
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "ai_engine"))

from rag_engine import RAGEngine

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

engine = RAGEngine()

CAREERS = [
    "web developer",
    "software developer",
    "database administrator",
    "data analyst",
    "software tester",
    "ICT security specialist"
]

references = []
skill_records = []
unresolved = []

print("=" * 60)
print("BUILDING RESEARCH REFERENCE EVIDENCE")
print("=" * 60)

for career in CAREERS:

    print("\nProcessing:", career)

    occupations = engine.retrieve_occupation(
        career
    )

    exact = [
        item for item in occupations
        if item["preferredLabel"].casefold()
        == career.casefold()
    ]

    if not exact:

        unresolved.append({
            "career": career,
            "candidate_occupations": [
                item["preferredLabel"]
                for item in occupations
            ]
        })

        print("Exact occupation not found.")
        continue

    occupation = exact[0]

    skills = engine.retrieve_required_skills(
        occupation["conceptUri"],
        limit=10000
    )

    essential = [
        item for item in skills
        if item["importance"] == "essential"
    ]

    optional = [
        item for item in skills
        if item["importance"] == "optional"
    ]

    references.append({

        "career": career,

        "occupation": occupation,

        "essential_skills": essential,

        "optional_skills": optional,

        "all_required_skills": skills,

        "source": "ESCO v1.2.1"

    })

    for skill in skills:

        skill_records.append({

            "career": career,

            "occupation_uri":
                occupation["conceptUri"],

            "skill": skill["skill"],

            "skill_uri": skill["skill_uri"],

            "importance": skill["importance"],

            "description": skill["description"]

        })

    print("Essential competencies:", len(essential))
    print("Optional competencies:", len(optional))


# Export reference evidence

with open(
    RESULTS / "llm_reference_evidence.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        references,
        file,
        indent=4,
        ensure_ascii=False
    )


pd.DataFrame(skill_records).to_csv(

    RESULTS / "llm_reference_skills.csv",

    index=False

)


with open(
    RESULTS / "unresolved_careers.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        unresolved,
        file,
        indent=4
    )


print("\nREFERENCE EVIDENCE SUMMARY")

print("Target careers:", len(CAREERS))
print("Resolved careers:", len(references))
print("Unresolved careers:", len(unresolved))
print("Reference skill records:", len(skill_records))

print("\nREFERENCE EVIDENCE COMPLETE")
