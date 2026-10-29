import glob
import pyarrow.ipc as ipc
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score

# 1. Load detections CSV
df = pd.read_csv(r'C:\Dataset\modern\openfake_detections.csv')

# 2. Load type column from arrow shards
shards = sorted(glob.glob(r'C:\Dataset\modern\OpenFake\test\data-*.arrow'))
types = []
for s in shards:
    with ipc.open_stream(s) as reader:
        types.extend(reader.read_all().select(['type']).column('type').to_pylist())
df['type'] = types

print('=' * 85)
print('(1) STATUS COUNTS PER LABEL x TYPE (VIDEO/IMAGE) WITH USABLE-FACE YIELD')
print('=' * 85)

for (lbl, tp), grp in df.groupby(['label', 'type']):
    tot = len(grp)
    n_ok = sum(grp['status'] == 'ok')
    n_no_face = sum(grp['status'] == 'no_face')
    n_multi = sum(grp['status'] == 'multi_face')
    n_too_small = sum(grp['status'] == 'too_small')
    yield_pct = (n_ok / tot) * 100.0
    print(f'Label: {lbl:<4} | Type: {tp:<5} | Total: {tot:<5} | Usable (ok): {n_ok:<5} ({yield_pct:.2f}%) | No Face: {n_no_face:<5} | Multi Face: {n_multi:<4} | Too Small: {n_too_small}')

print('\n' + '=' * 85)
print('(2) CROSS-TAB: TYPE x LABEL FOR USABLE FACES ONLY (status == "ok")')
print('=' * 85)
df_ok = df[df['status'] == 'ok'].copy()
ctab = pd.crosstab(df_ok['type'], df_ok['label'], margins=True)
print(ctab)

print('\nProportions (% of column):')
print((pd.crosstab(df_ok['type'], df_ok['label'], normalize='columns') * 100).round(2))

print('\n' + '=' * 85)
print('(3) METADATA SHORTCUT DECISION TREE (DEPTH 3, 5-FOLD CV)')
print('=' * 85)

y = (df_ok['label'] == 'fake').astype(int).values
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Model A: ONLY type flag
X_type = (df_ok['type'] == 'video').astype(float).values.reshape(-1, 1)
oof_type = np.zeros(len(df_ok))

for tr, val in kf.split(X_type):
    dt = DecisionTreeClassifier(max_depth=3, random_state=42)
    dt.fit(X_type[tr], y[tr])
    oof_type[val] = dt.predict_proba(X_type[val])[:, 1]

auc_type = roc_auc_score(y, oof_type)
print('Model A: DecisionTree (depth=3) on ONLY type flag [video vs image]:')
print(f'  5-fold CV ROC-AUC: {auc_type:.4f}')

# Model B: [type, width, height, format, bytes]
df_feat = pd.DataFrame()
df_feat['is_video'] = (df_ok['type'] == 'video').astype(float)
df_feat['width'] = df_ok['width'].astype(float)
df_feat['height'] = df_ok['height'].astype(float)
df_feat['bytes'] = df_ok['bytes'].astype(float)

# One-hot format
fmt_dummies = pd.get_dummies(df_ok['format'], prefix='fmt', drop_first=True)
df_feat = pd.concat([df_feat, fmt_dummies], axis=1)

X_all = df_feat.values
oof_all = np.zeros(len(df_ok))

for tr, val in kf.split(X_all):
    dt_all = DecisionTreeClassifier(max_depth=3, random_state=42)
    dt_all.fit(X_all[tr], y[tr])
    oof_all[val] = dt_all.predict_proba(X_all[val])[:, 1]

auc_all = roc_auc_score(y, oof_all)
print('\nModel B: DecisionTree (depth=3) on [type, width, height, format, bytes]:')
print(f'  5-fold CV ROC-AUC: {auc_all:.4f}')

# Fit on all to show feature importances
dt_full = DecisionTreeClassifier(max_depth=3, random_state=42)
dt_full.fit(X_all, y)
print('\nFeature importances (Model B):')
for col, imp in zip(df_feat.columns, dt_full.feature_importances_):
    print(f'  {col:<15}: {imp:.4f}')
