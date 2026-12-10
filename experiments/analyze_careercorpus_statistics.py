"""Paired exploratory analysis of CareerCorpus mapping yield; no accuracy claims."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

parser = argparse.ArgumentParser()
parser.add_argument('--input', type=Path, default=Path('results/experiment_careercorpus/records.csv'))
parser.add_argument('--output', type=Path, default=Path('results/publication_statistics/careercorpus_paired.csv'))
args = parser.parse_args()
df = pd.read_csv(args.input)
assert not df.duplicated(['evaluation_id','configuration']).any()
p = df.pivot(index='evaluation_id', columns='configuration', values=['unique_mapped_skills','seconds','any_match'])
assert not p.isna().any().any()
a = p['any_match']['skills_only'].astype(str).str.lower().eq('true')
b = p['any_match']['full_evidence'].astype(str).str.lower().eq('true')
d = (p['unique_mapped_skills']['full_evidence']-p['unique_mapped_skills']['skills_only']).astype(float).to_numpy()
rng=np.random.default_rng(42)
ix=rng.integers(0,len(d),(20000,len(d)))
lo,hi=np.quantile(d[ix].mean(axis=1),[.025,.975])
ml,mh=np.quantile((b.astype(int)-a.astype(int)).to_numpy()[ix].mean(axis=1),[.025,.975])*100
gain=int((~a&b).sum()); loss=int((a&~b).sum())
result=dict(n_pairs=len(d),mean_additional_mapped_skills=d.mean(),yield_ci_low=lo,yield_ci_high=hi,increased=int((d>0).sum()),decreased=int((d<0).sum()),unchanged=int((d==0).sum()),match_rate_difference_pp=(b.mean()-a.mean())*100,match_difference_ci_low_pp=ml,match_difference_ci_high_pp=mh,newly_matched=gain,newly_unmatched=loss,exact_mcnemar_p=binomtest(gain,gain+loss,.5).pvalue if gain+loss else 1.0,mean_added_seconds=float((p['seconds']['full_evidence']-p['seconds']['skills_only']).mean()),bootstrap_seed=42,bootstrap_replicates=20000)
args.output.parent.mkdir(parents=True,exist_ok=True)
pd.DataFrame([result]).to_csv(args.output,index=False)
print(pd.Series(result).to_string())
