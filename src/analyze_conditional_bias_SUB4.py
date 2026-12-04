"""Summaries for conditional_bias_SUB4.py: mean signed difference by region (with Monte Carlo SE)
and mean absolute regional difference per score. Writes results/conditional_bias_summary_SUB4.csv."""
import glob
import numpy as np
import pandas as pd
from pathlib import Path
RES = Path(__file__).resolve().parent.parent / 'results'
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(RES / 'conditional_bias_*_SUB4.csv')))
               if 'summary' not in f])
g = d.groupby(['scenario', 'pair', 'N', 'rho', 'metric', 'score', 'region'])['D']
s = g.agg(mean='mean', sd='std', n='count').reset_index()
s['se'] = s.sd / np.sqrt(s.n)
E = d.groupby(['scenario', 'pair', 'N', 'rho', 'metric', 'score', 'region'])[['E1', 'E2']].mean().reset_index()
s = s.merge(E)
s.to_csv(RES / 'conditional_bias_summary_SUB4.csv', index=False)
s.to_csv(RES / 'conditional_bias_summary_SUB4.csv', index=False)
s['absmean'] = s['mean'].abs()
pd.set_option('display.width', 250)
for metric, scores in (('calibration', ['raw_z', 'kelley', 'sqrt_alpha', 'sqrt_exact']),
                       ('conditional', ['raw_z', 'sqrt_alpha', 'disatten_alpha', 'disatten_exact'])):
    t = s[(s.metric == metric) & s.score.isin(scores)]
    print(f'\n=== {metric}: mean over regions of |mean D|, by scenario (N=1000, pair .60/.90, average over rho) ===')
    x = t[(t.N == 1000) & (t.pair == '0.6/0.9')].groupby(['scenario', 'score']).absmean.mean().unstack()[scores]
    print(x.round(3))
    print(f'--- same, N=300 ---')
    x = t[(t.N == 300) & (t.pair == '0.6/0.9')].groupby(['scenario', 'score']).absmean.mean().unstack()[scores]
    print(x.round(3))
    print(f'--- pair .75/.85, N=1000 ---')
    x = t[(t.N == 1000) & (t.pair == '0.75/0.85')].groupby(['scenario', 'score']).absmean.mean().unstack()[scores]
    print(x.round(3))
    print(f'--- signed mean D by region, pair .60/.90, N=1000 (avg over rho) ---')
    x = t[(t.N == 1000) & (t.pair == '0.6/0.9')].groupby(['scenario', 'score', 'region'])['mean'].mean().unstack()
    print(x.round(3).to_string())
