"""Count session files that cannot be used (single sample or corrupted archive) per garage (Supplementary Table S1)."""
import os, glob, gzip, collections, pandas as pd
ROOT="/home/claude/ext/ACN-Data-Static/time series data"
cnt=collections.Counter(); per=collections.Counter(); bad=[]
for site in sorted(glob.glob(ROOT+"/*/*")):
    s=site.split("/")[-2]+"/"+site.split("/")[-1]
    for f in glob.glob(site+"/*.csv.gz"):
        try:
            with gzip.open(f,"rt") as h:
                lines=[next(h,None) for _ in range(3)]
        except Exception as e:
            cnt["unreadable gzip"]+=1; per[s]+=1; bad.append((s,f,"gzip")); continue
        data=[l for l in lines[1:] if l and l.strip()]
        if len(data)<2:
            cnt[f"{len(data)} data rows"]+=1; per[s]+=1; bad.append((s,f,f"rows{len(data)}"))
print(cnt, sum(cnt.values())); print(per)
v=pd.read_csv("/home/claude/work/hourly/_validation.csv"); files={s.split('/')[-2]+'/'+s.split('/')[-1]:len(glob.glob(s+'/*.csv.gz')) for s in glob.glob(ROOT+'/*/*')}
for s,nf in sorted(files.items()): print(s, nf, (v.site==s).sum(), nf-(v.site==s).sum())
