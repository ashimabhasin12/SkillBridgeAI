"""Exploratory crosswalk + unambiguous ESCO vocabulary audit.
No curriculum exposure or self-reported skill is treated as verified proficiency.
"""
import sqlite3
import sys
import re
import unicodedata
import time
from pathlib import Path
from collections import defaultdict
from contextlib import closing
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ai_engine"))
from gap_analyzer import GapAnalyzer

def norm(x):
    return re.sub(r"\\s+", " ", unicodedata.normalize("NFKC", str(x)).casefold()).strip()

def phrases(*fields):
    return {norm(p) for f in fields for p in re.split(r"[,;\\n]+", str(f)) if norm(p)}

def main():
    started = time.perf_counter()
    old = ROOT / "results" / "version_2"
    dest = ROOT / "results" / "experiment_4_v3"
    dest.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(old / "experiment_4_v2_students.csv")
    cross = pd.read_csv(old / "competency_crosswalk_v2_preliminary.csv").fillna("")
    assert set(cross.review_decision) <= {"Equivalent", "Related", "Not supported"}
    db = ROOT / "database" / "skillbridge.db"
    if not db.is_file():
        raise FileNotFoundError(db)
    with closing(sqlite3.connect(db)) as conn:
        students = pd.read_sql_query("SELECT student_id, technical_skills, programming_languages, soft_skills, job_role_aspiration FROM student_profiles", conn).fillna("")
        vocab = pd.read_sql_query("SELECT conceptUri, preferredLabel, altLabels FROM esco_skills", conn).fillna("")
    students = students.merge(base, on="student_id", validate="one_to_one")
    assert len(students) == len(base)
    assert (students.job_role_aspiration == students.target_role).all()
    index = defaultdict(set)
    labels = {}
    for r in vocab.itertuples(index=False):
        labels[r.conceptUri] = r.preferredLabel
        for name in [r.preferredLabel, *r.altLabels.splitlines()]:
            if norm(name):
                index[norm(name)].add(r.conceptUri)
    decisions = defaultdict(set)
    by_phrase = defaultdict(set)
    for r in cross.itertuples(index=False):
        key = (r.target_role, r.occupation_uri, norm(r.student_phrase))
        decisions[(*key, r.esco_uri)].add(r.review_decision)
        by_phrase[key].add(r.esco_uri)
    analyzer = GapAnalyzer()
    requirements = {}
    for uri in students.occupation_uri.unique():
        req = analyzer.get_required_skills(uri)
        assert req, f"No requirements: {uri}"
        assert len({r["skill_uri"] for r in req}) == len(req), "Duplicate occupational requirements"
        requirements[uri] = {r["skill_uri"]: 2 if r["importance"] == "essential" else 1 for r in req}
    records, evidence, reviews = [], [], {}
    for s in students.itertuples(index=False):
        weights = requirements[s.occupation_uri]
        assert len(weights) == s.required_competencies
        equiv, related, exact = set(), set(), set()
        for phrase in phrases(s.technical_skills, s.programming_languages, s.soft_skills):
            key = (s.target_role, s.occupation_uri, phrase)
            hits = index.get(phrase, set())
            for uri in sorted((hits | by_phrase.get(key, set())) & weights.keys()):
                d = decisions.get((*key, uri), set())
                conflict = len(d) > 1
                eq = d == {"Equivalent"}
                rel = d == {"Related"}
                # Never override an explicit related or unsupported decision.
                lex = len(hits) == 1 and uri in hits and (not d or eq)
                if eq: equiv.add(uri)
                if rel: related.add(uri)
                if lex: exact.add(uri)
                status = "conflict" if conflict else "equivalent" if eq else "related" if rel else "unsupported" if d else "exact_candidate" if lex else "ambiguous_candidate"
                row = dict(target_role=s.target_role, occupation_uri=s.occupation_uri,
                           student_phrase=phrase, esco_uri=uri, esco_label=labels.get(uri, ""),
                           preliminary_decision=" | ".join(sorted(d)), vocabulary_hit_count=len(hits),
                           status=status, independent_validation=False)
                reviews[(*key, uri)] = row
                if eq or rel or lex:
                    evidence.append(dict(student_id=s.student_id, **row))
        union = equiv | exact
        def coverage(ids):
            return round(100 * sum(weights[i] for i in ids) / sum(weights.values()), 2)
        a,b,c = coverage(equiv),coverage(union),coverage(union | related)
        assert 0 <= a <= b <= c <= 100
        records.append(dict(student_id=s.student_id,target_role=s.target_role,
                            v2_direct_coverage=s.v2_direct_combined_coverage,
                            crosswalk_equivalent_coverage=a,
                            vocabulary_augmented_provisional_coverage=b,
                            related_inclusive_exploratory_coverage=c,
                            additional_exact_candidates=len(union-equiv),
                            required_competencies=len(weights)))
    df = pd.DataFrame(records)
    if df.empty: raise RuntimeError("No evaluated profiles")
    metrics = ["v2_direct_coverage","crosswalk_equivalent_coverage",
               "vocabulary_augmented_provisional_coverage","related_inclusive_exploratory_coverage",
               "additional_exact_candidates"]
    roles = df.groupby("target_role")[metrics].mean().reset_index()
    summary = dict(evaluated_profiles=len(df), **df[metrics].mean().to_dict(),
                   profiles_with_added_candidates=int((df.additional_exact_candidates>0).sum()),
                   independently_validated=False, student_proficiency_validated=False,
                   execution_time_seconds=round(time.perf_counter()-started,4))
    review = pd.DataFrame(list(reviews.values()))
    if not review.empty:
        review["independent_review_decision"] = ""
    df.to_csv(dest/"students.csv",index=False)
    roles.to_csv(dest/"roles.csv",index=False)
    pd.DataFrame([summary]).to_csv(dest/"summary.csv",index=False)
    pd.DataFrame(evidence).to_csv(dest/"evidence.csv",index=False)
    review.to_csv(dest/"mapping_review.csv",index=False)
    print(roles.round(4).to_string(index=False))
    for k,v in summary.items(): print(k,":",v)
    print("Results:",dest)
    print("Exploratory mapping audit only; no OaSIS integration or proficiency claim.")

if __name__ == "__main__":
    main()
