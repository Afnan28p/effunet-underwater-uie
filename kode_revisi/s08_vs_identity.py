"""Uji berpasangan per citra: model (rata-rata 3 seed) vs IDENTITY (masukan tanpa diproses).
Wilcoxon dua sisi; dijalankan pada per_citra/ dari hasil_revisi.zip. Tanpa koreksi Holm (deskriptif)."""
import sys, os, pandas as pd
from scipy.stats import wilcoxon
D = sys.argv[1]
M = ['MSE','PSNR','SSIM7','SSIM11','LPIPS','dE2000']
LOWER = {'MSE','LPIPS','dE2000'}
def rd(n): return pd.read_csv(os.path.join(D, n)).set_index('file')[M]
def sm(tag, p): return sum(rd(f'{tag}__{p}-S{s}.csv') for s in (42,43,44))/3
rows=[]
for tag in ['val','euvptest','uieb890']:
    I = rd(f'{tag}__IDENTITY.csv')
    for name, df in [('Adam',sm(tag,'ADAM')),('AdamW',sm(tag,'ADAMW')),('SGD+momentum',sm(tag,'SGDM')),
                     ('Adam (encoder acak)',sm(tag,'ABL-RAND-ADAM')),('Adam (encoder dibekukan)',sm(tag,'ABL-FROZ-ADAM')),
                     ('Adam LR 3e-4 (S42)',rd(f'{tag}__LR-ADAM-0.0003-S42.csv')),('Ancuti 2018',rd(f'{tag}__ANCUTI.csv'))]:
        df = df.loc[I.index]
        for m in M:
            d = df[m]-I[m]; b = (d<0) if m in LOWER else (d>0)
            rows.append(dict(dataset=tag, metode=name, metrik=m, mean_metode=df[m].mean(), mean_identity=I[m].mean(),
                             selisih=d.mean(), persen_lebih_baik=100*b.mean(), p_wilcoxon=wilcoxon(df[m],I[m]).pvalue))
pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
