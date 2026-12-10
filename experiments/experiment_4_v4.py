"""OaSIS evidence audit: read-only, no proficiency or accuracy claims."""
import sqlite3, re, unicodedata, time
from pathlib import Path
from collections import Counter
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / 'database' / 'skillbridge.db'
OUT = ROOT / 'results' / 'experiment_4_v4'
OUT.mkdir(parents=True, exist_ok=True)
start = time.perf_counter()
def norm(x):
    return re.sub(r'[^\w+#]+', ' ', unicodedata.normalize('NFKC', str(x)).casefold()).strip()
def phrases(*fields):
    return {norm(p) for f in fields for p in re.split(r'[,;\n]+', str(f)) if norm(p)}
if not DB.is_file():
    raise FileNotFoundError(DB)
with sqlite3.connect(DB.as_uri()+'?mode=ro', uri=True) as con:
    students = pd.read_sql_query('SELECT student_id, technical_skills, programming_languages, soft_skills, job_role_aspiration FROM student_profiles', con).fillna('')
    skills = pd.read_sql_query('SELECT * FROM skills_oasis_2025_v1_1', con)
    guide = pd.read_sql_query('SELECT * FROM guide_oasis_2025_v4_0', con)
assert students.student_id.is_unique
code, label = 'Code OaSIS', 'OaSIS 2021 Labels'
dims = [c for c in skills.columns if c not in (code,label)]
assert len(dims)==33, dims
assert not students.empty and not skills.empty
queries = {'Software Developer':['software developer','software programmer'], 'Data Scientist':['data scientist'], 'AI Engineer':['artificial intelligence','machine learning','data scientist'], 'Cybersecurity Expert':['cybersecurity','cyber security','information systems security'], 'Cloud Architect':['cloud architect','cloud computing','information systems'], 'Business Analyst':['business analyst','business systems','business management']}
role_rows=[]
for role in sorted(students.job_role_aspiration.unique()):
    scored=[]
    for _, row in skills[[code,label]].dropna().drop_duplicates().iterrows():
        name=norm(row[label]); scores=[]
        for q in queries.get(role,[role]):
            q=norm(q); a,b=set(q.split()),set(name.split()); overlap=len(a&b)
            scores.append((overlap/len(a|b) if a|b else 0)+ (2 if q==name else 1 if q and q in name else 0))
        score=max(scores)
        if score>0: scored.append((score,str(row[code]),str(row[label])))
    scored.sort(key=lambda t:(-t[0],t[1],t[2]))
    for rank,(score,c,n) in enumerate(scored[:10],1):
        role_rows.append(dict(target_role=role,rank=rank,oasis_code=c,oasis_label=n,lexical_score=round(score,4),review_decision='',review_notes=''))
    if not scored: role_rows.append(dict(target_role=role,rank='',oasis_code='',oasis_label='',lexical_score='',review_decision='',review_notes='No lexical candidates'))
role_file=OUT/'occupation_candidates.csv'
# Do not overwrite reviewer decisions on rerun.
if not role_file.exists(): pd.DataFrame(role_rows).to_csv(role_file,index=False)
counts=Counter(); evidence=[]; profiles=[]
index={norm(d):d for d in dims}
for s in students.itertuples(index=False):
    ps=phrases(s.technical_skills,s.programming_languages,s.soft_skills)
    counts.update(ps)
    hits={index[p] for p in ps if p in index}
    for p in sorted(ps & index.keys()):
        evidence.append(dict(student_id=s.student_id,target_role=s.job_role_aspiration,student_phrase=p,oasis_dimension=index[p],mapping_type='Exact normalized label',independently_validated=False))
    profiles.append(dict(student_id=s.student_id,target_role=s.job_role_aspiration,reported_phrase_count=len(ps),exact_dimension_count=len(hits),dimension_vocabulary_overlap_pct=100*len(hits)/len(dims)))
review=[]
for p,n in counts.most_common():
    for d in dims:
        review.append(dict(student_phrase=p,profiles_reporting_phrase=n,oasis_dimension=d,exact_label_match=norm(d)==p,review_decision='',review_notes=''))
review_file=OUT/'skill_mapping_review.csv'
if not review_file.exists(): pd.DataFrame(review).to_csv(review_file,index=False)
pd.DataFrame(evidence,columns=['student_id','target_role','student_phrase','oasis_dimension','mapping_type','independently_validated']).to_csv(OUT/'exact_evidence.csv',index=False)
pd.DataFrame(profiles).to_csv(OUT/'students.csv',index=False)
guide.to_csv(OUT/'oasis_guide.csv',index=False)
skills[[code,label]+dims].to_csv(OUT/'occupation_ratings.csv',index=False)
summary=dict(profiles=len(students),roles=students.job_role_aspiration.nunique(),oasis_dimensions=len(dims),unique_reported_phrases=len(counts),profiles_with_exact_label_overlap=sum(x['exact_dimension_count']>0 for x in profiles),mean_dimension_vocabulary_overlap_pct=sum(x['dimension_vocabulary_overlap_pct'] for x in profiles)/len(profiles),occupation_mapping_validated=False,student_proficiency_validated=False,elapsed_seconds=round(time.perf_counter()-start,3))
pd.DataFrame([summary]).to_csv(OUT/'summary.csv',index=False)
for k,v in summary.items(): print(f'{k}: {v}')
print('Saved:',OUT)
print('Vocabulary overlap only; no occupational coverage claim. Review occupation and skill candidates before scoring.')
