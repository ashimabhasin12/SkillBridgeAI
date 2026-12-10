"""OaSIS vocabulary crosswalk audit; no proficiency or readiness claims."""
from pathlib import Path
import sqlite3
import re
import pandas as pd
import time

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "experiment_4_v4"
OUT = ROOT / "results" / "experiment_4_v5"

RULES = {
    "problem solving": [("Problem Solving", "Equivalent")],
    "time management": [("Time Management", "Equivalent")],
    **{x: [("Digital Systems Production", "Related")] for x in
       ["python", "java", "c++", "c#", "go", "r", "javascript",
        "cloud computing", "blockchain", "machine learning"]},
    "cybersecurity": [("Digital Literacy", "Related")],
    "sql": [("Digital Literacy", "Related")],
    "data analysis": [("Numeracy", "Related")],
    "communication": [("Oral Communication: Oral Expression", "Related"),
                      ("Writing", "Related")],
    "teamwork": [("Coordinating", "Related")],
    "leadership": [("Management of Personnel Resources", "Related")],
    "adaptability": [],
}

def audit(students, review, guide, candidates, ratings):
    dims = set(ratings.columns) - {"Code OaSIS", "OaSIS 2021 Labels"}
    definitions = dict(zip(guide["Name"], guide["Description"].fillna("")))
    assert students.student_id.is_unique
    rows, evidence, mapping = [], [], []
    for phrase, group in review.groupby("student_phrase"):
        phrase = str(phrase).strip().casefold()
        for row in group.itertuples(index=False):
            dim = row.oasis_dimension
            decision = dict(RULES.get(phrase, [])).get(dim, "Unresolved")
            mapping.append({"student_phrase": phrase, "oasis_dimension": dim,
                "decision": decision, "definition": definitions.get(dim, ""),
                "independently_validated": False})
    for student in students.itertuples(index=False):
        phrases = {p.strip().casefold() for field in
                   [student.technical_skills, student.programming_languages, student.soft_skills]
                   for p in re.split(r"[,;\n]+", str(field)) if p.strip()}
        exact, related = set(), set()
        for phrase in sorted(phrases):
            for dim, relation in RULES.get(phrase, []):
                assert dim in dims and definitions.get(dim), dim
                (exact if relation == "Equivalent" else related).add(dim)
                evidence.append({"student_id": student.student_id,
                    "target_role": student.job_role_aspiration, "student_phrase": phrase,
                    "oasis_dimension": dim, "relation": relation,
                    "independently_validated": False})
        rows.append({"student_id": student.student_id, "target_role": student.job_role_aspiration,
            "strict_dimension_count": len(exact),
            "related_only_dimension_count": len(related - exact),
            "inclusive_dimension_count": len(exact | related),
            "strict_vocabulary_overlap_pct": 100*len(exact)/len(dims),
            "inclusive_exploratory_overlap_pct": 100*len(exact | related)/len(dims)})
    df = pd.DataFrame(rows)
    assert (df.strict_dimension_count <= df.inclusive_dimension_count).all()
    assert df.inclusive_dimension_count.le(len(dims)).all()
    summary = {"profiles": len(df), "dimensions": len(dims),
        "profiles_with_strict_match": int(df.strict_dimension_count.gt(0).sum()),
        "profiles_with_any_candidate": int(df.inclusive_dimension_count.gt(0).sum()),
        "mean_strict_overlap_pct": df.strict_vocabulary_overlap_pct.mean(),
        "mean_inclusive_exploratory_overlap_pct": df.inclusive_exploratory_overlap_pct.mean(),
        "independently_validated": False, "occupation_mapping_validated": False,
        "student_proficiency_validated": False}
    return df, pd.DataFrame(evidence), pd.DataFrame(mapping), summary

def main():
    start = time.perf_counter()
    with sqlite3.connect(ROOT / "database" / "skillbridge.db") as conn:
        students = pd.read_sql_query("SELECT student_id, technical_skills, programming_languages, soft_skills, job_role_aspiration FROM student_profiles", conn).fillna("")
    review, guide, candidates, ratings = [pd.read_csv(SRC / name) for name in
        ["skill_mapping_review.csv", "oasis_guide.csv", "occupation_candidates.csv", "occupation_ratings.csv"]]
    df, evidence, mapping, summary = audit(students, review, guide, candidates, ratings)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "students.csv", index=False)
    evidence.to_csv(OUT / "evidence.csv", index=False)
    mapping.to_csv(OUT / "mapping_review.csv", index=False)
    candidates.to_csv(OUT / "occupation_review.csv", index=False)
    df.groupby("target_role").agg(profiles=("student_id","count"),
        mean_strict_overlap_pct=("strict_vocabulary_overlap_pct","mean"),
        mean_inclusive_exploratory_overlap_pct=("inclusive_exploratory_overlap_pct","mean")).to_csv(OUT / "roles.csv")
    summary["elapsed_seconds"] = time.perf_counter() - start
    pd.DataFrame([summary]).to_csv(OUT / "summary.csv", index=False)
    for k,v in summary.items(): print(f"{k}: {v}")
    print("Vocabulary audit only; related mappings are not equivalent.")
    print("Results:", OUT)

if __name__ == "__main__":
    main()
