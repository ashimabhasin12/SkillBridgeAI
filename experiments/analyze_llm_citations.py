"""Audit explicit ESCO/OaSIS identifier mentions, not semantic entailment."""
import argparse
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PATTERN = re.compile(r'\b(?:CA|E)\d+\b')
SOURCE = re.compile(r'\[((?:CA|E)\d+)\]')

def audit(path, output):
    df = pd.read_csv(path).fillna('')
    assert not df.duplicated(['model','mode','scenario_id']).any()
    rows = []
    for row in df.itertuples(index=False):
        available = set(SOURCE.findall(row.knowledge))
        mentions = PATTERN.findall(row.response)
        invalid = [x for x in mentions if x not in available]
        rows.append(dict(run_id=row.run_id, model=row.model, mode=row.mode,
                         scenario_id=row.scenario_id, has_identifier=bool(mentions),
                         identifier_mentions=len(mentions), invalid_mentions=len(invalid),
                         original_identifier_mentions=row.citation_count,
                         identifiers=';'.join(mentions), invalid_identifiers=';'.join(invalid)))
    records = pd.DataFrame(rows)
    summary = records.groupby(['model','mode']).agg(
        responses=('run_id','count'), responses_with_identifier=('has_identifier','sum'),
        identifier_mentions=('identifier_mentions','sum'), invalid_mentions=('invalid_mentions','sum'),
        original_identifier_mentions=('original_identifier_mentions','sum')).reset_index()
    summary['response_identifier_rate_pct'] = 100*summary.responses_with_identifier/summary.responses
    output.mkdir(parents=True,exist_ok=True)
    records.to_csv(output/'citation_audit_records.csv',index=False)
    summary.to_csv(output/'citation_audit_summary.csv',index=False)
    print(summary.to_string(index=False))
    print('Explicit identifier mentions only; ranges are not expanded; factual support requires review.')

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'results/experiment_llm_exploratory_v2/results.csv')
    parser.add_argument('--output',type=Path,default=ROOT/'results/experiment_llm_citation_audit')
    args=parser.parse_args()
    audit(args.input,args.output)
