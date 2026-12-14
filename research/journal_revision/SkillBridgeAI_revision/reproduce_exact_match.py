"""Run: python reproduce_exact_match.py SkillBridgeAI_Validation.zip
Uses frozen V4 demand and the original computing-course filter; no model calls.
"""
import csv, io, re, sys, zipfile
from pathlib import Path

def read(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))))
def write(name, rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
OUT=Path(__file__).resolve().parent
with zipfile.ZipFile(sys.argv[1]) as z:
    courses=[r for r in read(z,'tru_curriculum.csv') if r['category']=='computing' and r['status']=='extracted_review_required' and r['learning_outcomes'].strip() and r['source'].strip()]
    with zipfile.ZipFile(io.BytesIO(z.read('curriculum_audit_files.zip'))) as n:
        original=read(n,'experiment_3_v4\\skill_alignment.csv')
assert len(courses)==len({r['course_code'] for r in courses})==18
results=[]; evidence=[]; summary=[]; frozen=[]
for config,fields in [('comp_outcomes',['learning_outcomes']),('comp_full',['learning_outcomes','description','topics'])]:
    baseline=[r for r in original if r['configuration']==config]
    weights={(r['skill_group'],r['skill']):int(r['job_advertisements']) for r in baseline}
    assert len(baseline)==len(weights)==61
    frozen.append(weights)
    exact=[]
    for r in baseline:
        label=r['skill']; pattern=re.compile(r'(?<!\w)'+re.escape(label)+r'(?!\w)',re.I); support=set()
        for c in courses:
            for f in fields:
                t=c[f]; m=pattern.search(t)
                if m:
                    support.add(c['course_code']); evidence.append(dict(configuration=config,skill=label,skill_group=r['skill_group'],course_code=c['course_code'],evidence_field=f,evidence_text=t[max(0,m.start()-100):m.end()+100],source=c['source']))
        exact.append(dict(configuration=config,skill_group=r['skill_group'],skill=label,job_advertisements=int(r['job_advertisements']),academic_coverage=bool(support),supporting_courses='; '.join(sorted(support))))
    results.extend(exact)
    for group in ['technology','transferable','all']:
        for method,rows in [('V4 alias-inclusive',baseline),('Exact label only',exact)]:
            sub=[r for r in rows if group=='all' or r['skill_group']==group]; covered=[r for r in sub if str(r['academic_coverage']).lower()=='true']; total=sum(int(r['job_advertisements']) for r in sub)
            summary.append(dict(configuration=config,method=method,skill_group=group,courses=len(courses),competencies=len(sub),covered=len(covered),coverage_pct=round(100*len(covered)/len(sub),2),weighted_coverage_pct=round(100*sum(int(r['job_advertisements']) for r in covered)/total,2)))
assert frozen[0]==frozen[1]
write('curriculum_exact_match_results.csv',results); write('curriculum_exact_match_evidence.csv',evidence); write('curriculum_matching_comparison.csv',summary)
for r in summary:
    if r['skill_group']=='all': print(r)
