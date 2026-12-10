"""Exploratory curriculum ablation; preserves original experiment outputs."""
import re
import sys
import time
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from functools import lru_cache
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'ai_engine')]
from backend.employer import extract_technologies
from gap_analyzer import GapAnalyzer

OUT = ROOT / 'results' / 'experiment_3_v3'
OUT.mkdir(parents=True, exist_ok=True)
# Explicit exploratory dictionary: identical rules for courses and jobs.
TRANSFER = {
    'written communication': r'written communication|technical writing|professional writing|academic writing|writing skills',
    'oral communication': r'oral communication|verbal communication|public speaking|oral presentation[s]?',
    'teamwork': r'teamwork|team work|work in teams|working in teams|team collaboration|collaborative work',
    'leadership': r'leadership|leading teams|team leadership',
    'critical thinking': r'critical thinking|critical analysis|critically evaluate',
    'problem solving': r'problem[ -]solving|solve problems',
    'research': r'research methods|research skills|conduct research|research methodology',
    'project management': r'project management|project planning',
    'interpersonal communication': r'interpersonal communication|interpersonal skills',
    'conflict resolution': r'conflict resolution|conflict management|resolve conflicts',
    'negotiation': r'negotiation|negotiating',
    'ethical reasoning': r'ethical reasoning|ethical decision[ -]making|professional ethics|business ethics',
    'time management': r'time management|manage time',
    'decision making': r'decision[ -]making|make informed decisions',
    'analytical thinking': r'analytical thinking|analytical skills',
    'presentation skills': r'presentation skills|deliver presentations|give presentations',
}
PATTERNS = {k: re.compile(r'(?<!\w)(?:'+v+r')(?!\w)', re.I) for k,v in TRANSFER.items()}

def skills(text):
    soft = {('transferable', k) for k,p in PATTERNS.items() if p.search(text)}
    tech = set()
    for x in extract_technologies(text):
        label = str(x).strip()
        key = label.casefold().replace('-', ' ')
        if key in {'communication', 'teamwork', 'team work', 'problem solving'} or key in TRANSFER:
            soft.add(('transferable', 'teamwork' if key == 'team work' else key))
        else:
            tech.add(('technology', {'javascript':'JavaScript','sql':'SQL','html':'HTML','css':'CSS'}.get(key,label)))
    # Explicit lexical evidence; no inferred framework equivalences.
    for label in ('JavaScript', 'SQL', 'HTML', 'CSS'):
        if re.search(r'(?<![\\w])' + re.escape(label) + r'(?![\\w])', text, re.I):
            tech.add(('technology', label))
    return tech | soft

def main():
    start = time.perf_counter()
    with sqlite3.connect(ROOT / 'database' / 'skillbridge.db') as db:
        old = pd.read_sql_query('SELECT course_code, course_name, competencies FROM university_courses', db).fillna('')
        jobs = pd.read_sql_query('SELECT job_title, job_advertisement, required_skills FROM employer_jobs', db).fillna('')
    csv = pd.read_csv(ROOT / 'tru_curriculum.csv').fillna('')
    required = ['course_code','category','source_type','source','description','learning_outcomes','topics','status']
    if not set(required).issubset(csv.columns): raise ValueError('Missing curriculum columns')
    csv = csv[csv.status.eq('extracted_review_required') & csv.learning_outcomes.str.strip().ne('') & csv.source.str.strip().ne('')].copy()
    if csv.course_code.duplicated().any(): raise ValueError('Duplicate course codes')
    comp = csv[csv.category.eq('computing')]
    electives = csv[csv.category.eq('candidate_general_elective')]
    if old.empty or jobs.empty or comp.empty or electives.empty: raise ValueError('A required dataset is empty')
    # Compare source fields under identical extraction and demand rules.
    def outline_rows(frame, full):
        fields = ['learning_outcomes', 'description', 'topics'] if full else ['learning_outcomes']
        return [(r.course_code, str(getattr(r, field)), r.source, field)
                for r in frame.itertuples() for field in fields
                if str(getattr(r, field)).strip()]
    combined = pd.concat([comp, electives])
    configs = {
        'baseline_database': [(r.course_code, str(r.competencies), 'database', 'competencies') for r in old.itertuples()],
        'comp_outcomes': outline_rows(comp, False),
        'comp_full': outline_rows(comp, True),
        'combined_outcomes': outline_rows(combined, False),
        'combined_full': outline_rows(combined, True),
    }
    @lru_cache(maxsize=None)
    def cached_skills(text): return skills(text)
    demand = Counter()
    for r in jobs.itertuples():
        demand.update(cached_skills(str(r.required_skills)+' '+str(r.job_advertisement)))
    if not demand: raise RuntimeError('No industry skills extracted')
    print('Jobs:',len(jobs),'COMP:',len(comp),'candidate electives:',len(electives),flush=True)
    summaries=[]; align=[]; evidence=[]; occupation_rows=[]
    analyzer=GapAnalyzer()
    @lru_cache(maxsize=None)
    def uris(text):
        return frozenset(x['skill_uri'] for x in analyzer.extractor.extract(text) if x.get('skill_uri') and not x.get('ambiguous'))
    occupations={}
    for q in ['web developer','software developer','database','software tester','data analyst']:
        for occ in analyzer.search_occupations(q)[:5]:
            uri=occ['conceptUri']
            if uri not in occupations:
                occupations[uri]=(occ['preferredLabel'], analyzer.get_required_skills(uri))
    for name, rows in configs.items():
        t=time.perf_counter(); mapping=defaultdict(set); academic_uris=set()
        for code,txt,source,field in rows:
            for group,skill in sorted(cached_skills(txt)):
                mapping[(group,skill)].add(code)
                evidence.append(dict(configuration=name,course_code=code,skill=skill,skill_group=group,source=source,evidence_field=field,evidence_text=txt))
            academic_uris.update(uris(txt))
        for (group,skill),count in demand.most_common():
            support=mapping.get((group,skill),set())
            align.append(dict(configuration=name,skill_group=group,skill=skill,job_advertisements=count,industry_demand_percentage=100*count/len(jobs),academic_coverage=bool(support),supporting_courses='; '.join(sorted(support))))
        for group in ['technology','transferable','all']:
            keys=[k for k in demand if group=='all' or k[0]==group]; covered=[k for k in keys if mapping.get(k)]
            total=sum(demand[k] for k in keys)
            summaries.append(dict(configuration=name,skill_group=group,university_courses=len({r[0] for r in rows}),job_advertisements=len(jobs),industry_competencies=len(keys),covered_competencies=len(covered),potential_gaps=len(keys)-len(covered),academic_coverage_percentage=round(100*len(covered)/len(keys),2) if keys else None,demand_weighted_coverage_percentage=round(100*sum(demand[k] for k in covered)/total,2) if total else None,configuration_processing_seconds=round(time.perf_counter()-t,4)))
        for uri,(label,required_skills) in occupations.items():
            if not required_skills: continue
            req={x['skill_uri'] for x in required_skills}; essential={x['skill_uri'] for x in required_skills if x['importance']=='essential'}
            occupation_rows.append(dict(configuration=name,occupation=label,occupation_uri=uri,required_competencies=len(req),covered_competencies=len(req & academic_uris),overall_coverage=round(100*len(req & academic_uris)/len(req),2),essential_coverage=round(100*len(essential & academic_uris)/len(essential),2) if essential else None))
        print('Completed:',name,flush=True)
    summary=pd.DataFrame(summaries); alignment=pd.DataFrame(align)
    summary.to_csv(OUT/'summary.csv',index=False); alignment.to_csv(OUT/'skill_alignment.csv',index=False)
    alignment[~alignment.academic_coverage].to_csv(OUT/'priority_gaps.csv',index=False)
    pd.DataFrame(evidence).to_csv(OUT/'course_evidence.csv',index=False)
    pd.DataFrame(occupation_rows).to_csv(OUT/'occupation_alignment.csv',index=False)
    print(summary.to_string(index=False)); print('Total seconds:',round(time.perf_counter()-start,3)); print('Results:',OUT)
    print('Exploratory coverage only; no gold labels for precision/recall. Candidate electives are not confirmed degree requirements.')

if __name__=='__main__': main()
