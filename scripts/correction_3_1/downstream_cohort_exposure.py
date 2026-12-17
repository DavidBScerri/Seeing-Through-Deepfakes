"""Exposure of the E1 (200) and E4 non-landmark (100) cohorts, reconstructed
with the samplers in visual_classifier_robustness._sample_balanced_cohort and
landmark_calibration._load_non_landmark_cohort over the ORIGINAL test split.
Assumes the streaming index equals the manifest split_row_index (shard order).
"""
import pandas as pd, json
m=pd.read_csv('results/dataset_integrity/manifest_original.csv')
cnt=m.sha256.value_counts(); heavy=set(cnt[cnt>=24].index)
t=m[m.split=='test'].sort_values('split_row_index')
other=set(m[m.split!='test'].sha256)
cal=pd.read_csv('results/dataset_integrity/threshold_investigation/inputs/original_calibration_detailed_scores_sept2026.csv')
v=m[m.split=='validation'].set_index('split_row_index'); calsha=set(v.loc[cal['index'],'sha256'])
trainsha=set(m[m.split=='train'].sha256)
def strided(ix,k):
    step=len(ix)/k; return [ix[int(round(i*step))] for i in range(k)]
reals=t[t.label==0].split_row_index.tolist(); ais=t[t.label==1].split_row_index.tolist()
e1=set(strided(reals,100)+strided(ais,100)); e4=set(strided(reals,100))
out={}
for name,ix in (('E1_200',e1),('E4_non_landmark_100',e4)):
    d=t[t.split_row_index.isin(ix)]
    out[name]={'n':len(d),'unique':int(d.sha256.nunique()),'repeated_24plus_rows':int(d.sha256.isin(heavy).sum()),
     'rows_also_in_train':int(d.sha256.isin(trainsha).sum()),'rows_also_in_original_calibration_sample':int(d.sha256.isin(calsha).sum()),
     'rows_also_in_train_or_validation':int(d.sha256.isin(other).sum())}
print(json.dumps(out,indent=1))
json.dump(out,open('results/dataset_integrity/downstream_cohort_exposure.json','w'),indent=2)
