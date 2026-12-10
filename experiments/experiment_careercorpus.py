"""Exploratory cross-domain extraction evaluation; not a skill accuracy benchmark."""
import sys
import time
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'ai_engine')]
DATA = ROOT / 'datasets/processed/careercorpus/careercorpus_processed.csv'
OUT = ROOT / 'results/experiment_careercorpus'


def evaluate(df, extract):
    records, evidence = [], []
    for i, row in enumerate(df.itertuples(index=False), 1):
        for config, fields in [('skills_only', ['skills_text']), ('full_evidence', ['skills_text', 'education', 'experience'])]:
            text = '\n'.join(str(getattr(row, f)) for f in fields)
            t = time.perf_counter()
            matches = extract(text)
            elapsed = time.perf_counter() - t
            ids = {str(m['skill_uri']) for m in matches if m.get('skill_uri') and not m.get('ambiguous')}
            ambiguous = sum(bool(m.get('ambiguous')) for m in matches)
            records.append(dict(evaluation_id=row.evaluation_id, domain=row.domain, configuration=config, unique_mapped_skills=len(ids), any_match=bool(ids), ambiguous_items=ambiguous, seconds=elapsed))
            for uri in sorted(ids):
                evidence.append(dict(evaluation_id=row.evaluation_id, domain=row.domain, configuration=config, skill_uri=uri, independently_validated=False))
        if i % 25 == 0 or i == len(df):
            print(f'Processed {i}/{len(df)}', flush=True)
    return pd.DataFrame(records), pd.DataFrame(evidence, columns=['evaluation_id','domain','configuration','skill_uri','independently_validated'])


def main():
    from gap_analyzer import GapAnalyzer
    df = pd.read_csv(DATA).fillna('')
    required = {'evaluation_id','domain','skills_text','education','experience'}
    if not required <= set(df.columns) or df.empty or not df.evaluation_id.is_unique:
        raise ValueError('Invalid dataset schema or nonunique evaluation IDs')
    t = time.perf_counter()
    analyzer = GapAnalyzer()
    initialization = time.perf_counter() - t
    records, evidence = evaluate(df, analyzer.extractor.extract)
    assert len(records) == 2 * len(df)
    summary = records.groupby(['configuration','domain']).agg(resumes=('evaluation_id','size'), mean_mapped_skills=('unique_mapped_skills','mean'), match_rate=('any_match','mean'), mean_ambiguous_items=('ambiguous_items','mean'), mean_seconds=('seconds','mean'), median_seconds=('seconds','median'), p95_seconds=('seconds',lambda x:x.quantile(.95))).reset_index()
    overall = records.groupby('configuration').agg(resumes=('evaluation_id','size'), mean_mapped_skills=('unique_mapped_skills','mean'), match_rate=('any_match','mean'), mean_ambiguous_items=('ambiguous_items','mean'), mean_seconds=('seconds','mean'), median_seconds=('seconds','median'), p95_seconds=('seconds',lambda x:x.quantile(.95))).reset_index()
    overall['domain']='Overall'
    summary = pd.concat([summary,overall],ignore_index=True)
    summary['match_rate_pct']=summary.pop('match_rate')*100
    OUT.mkdir(parents=True,exist_ok=True)
    records.to_csv(OUT/'records.csv',index=False)
    evidence.to_csv(OUT/'mapping_evidence.csv',index=False)
    summary.to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame([dict(model_initialization_seconds=initialization,total_seconds=time.perf_counter()-t,skill_gold_labels_available=False,independently_validated=False)]).to_csv(OUT/'metadata.csv',index=False)
    print(summary.round(4).to_string(index=False))
    print('Results:', OUT)
    print('Exploratory match yield only; no precision, recall, F1 or proficiency claim.')

if __name__ == '__main__':
    main()
