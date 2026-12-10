"""V4 evidence-backed alias audit of frozen V3 results (no model rerun)."""
from pathlib import Path
import re
import time
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
V3 = ROOT / "results" / "experiment_3_v3"
OUT = ROOT / "results" / "experiment_3_v4"

# Narrow equivalent phrase only. Related concepts remain review candidates.
RULES = {
    "Web Development": ("equivalent", r"\b(?:web[ -]?site development|web application development|web development|design and develop a web project)\b"),
    "Cybersecurity": ("related", r"\b(?:network security|security engineering)\b"),
    "presentation skills": ("related", r"\b(?:oral presentation[s]?|present (?:their |your )?(?:findings|results))\b"),
    "analytical thinking": ("related", r"\b(?:critical analysis|analytical skills|think analytically)\b"),
    "Scrum": ("related", r"\bagile software development\b"),
}

def main():
    start = time.perf_counter()
    a = pd.read_csv(V3 / "skill_alignment.csv").fillna("")
    old = pd.read_csv(V3 / "summary.csv")
    c = pd.read_csv(ROOT / "tru_curriculum.csv").fillna("")
    c = c[c.status.eq("extracted_review_required") & c.learning_outcomes.str.strip().ne("") & c.source.str.strip().ne("")]
    assert not c.course_code.duplicated().any()
    a["academic_coverage"] = a.academic_coverage.astype(str).str.lower().map({"true": True, "false": False})
    assert a.academic_coverage.notna().all()
    assert not a.duplicated(["configuration", "skill_group", "skill"]).any()
    a["v3_coverage"] = a.academic_coverage
    a["match_method"] = a.academic_coverage.map({True:"v3_existing", False:"unmatched"})
    evidence = []
    for i,r in a.iterrows():
        if r.academic_coverage or r.configuration == "baseline_database" or r.skill not in RULES:
            continue
        kind, pattern = RULES[r.skill]
        frame = c[c.category.eq("computing")] if r.configuration.startswith("comp_") else c
        fields = ["learning_outcomes"] if r.configuration.endswith("outcomes") else ["description","learning_outcomes","topics"]
        support = set()
        for course in frame.itertuples():
            for field in fields:
                text = str(getattr(course,field))
                for m in re.finditer(pattern,text,re.I):
                    support.add(course.course_code)
                    evidence.append(dict(configuration=r.configuration,skill=r.skill,course_code=course.course_code,source=course.source,evidence_field=field,matched_phrase=m.group(),evidence_text=text[max(0,m.start()-100):m.end()+100],match_type=kind,review_status="pending_independent_review"))
        if support and kind == "equivalent":
            a.loc[i,["academic_coverage","supporting_courses","match_method"]] = [True,"; ".join(sorted(support)),"provisional_equivalent_alias"]
    rows=[]
    for (config,group), r in old.groupby(["configuration","skill_group"],sort=False):
        assert len(r)==1
        r=r.iloc[0].to_dict()
        sub=a[a.configuration.eq(config)]
        if group!="all": sub=sub[sub.skill_group.eq(group)]
        assert len(sub)==r["industry_competencies"]
        assert sub.v3_coverage.sum()==r["covered_competencies"]
        total=sub.job_advertisements.sum()
        covered=sub[sub.academic_coverage]
        r["v3_academic_coverage_percentage"]=r["academic_coverage_percentage"]
        r["v3_demand_weighted_coverage_percentage"]=r["demand_weighted_coverage_percentage"]
        r["covered_competencies"]=len(covered)
        r["potential_gaps"]=len(sub)-len(covered)
        r["academic_coverage_percentage"]=round(100*len(covered)/len(sub),2)
        r["demand_weighted_coverage_percentage"]=round(100*covered.job_advertisements.sum()/total,2)
        r.pop("configuration_processing_seconds",None)
        rows.append(r)
    OUT.mkdir(parents=True,exist_ok=True)
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/"summary.csv",index=False)
    a.to_csv(OUT/"skill_alignment.csv",index=False)
    a[~a.academic_coverage].to_csv(OUT/"priority_gaps.csv",index=False)
    pd.DataFrame(evidence,columns=["configuration","skill","course_code","source","evidence_field","matched_phrase","evidence_text","match_type","review_status"]).to_csv(OUT/"alias_review.csv",index=False)
    print(summary[summary.skill_group.eq("all")].to_string(index=False))
    print("Audit seconds:",round(time.perf_counter()-start,3))
    print("Results:",OUT)
    print("Exploratory alias audit only. Related matches are not counted. ESCO unchanged and not rerun. No accuracy or end-to-end runtime claim.")

if __name__=="__main__": main()
