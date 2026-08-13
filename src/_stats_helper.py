import pandas as pd

train = pd.read_csv(r"data\train_metadata.csv")
test = pd.read_csv(r"data\test_metadata.csv")

print("=== AGE ===")
print(f"Train: mean={train['age'].mean():.1f} median={train['age'].median():.0f} min={train['age'].min()} max={train['age'].max()}")
print(f"Test:  mean={test['age'].mean():.1f} median={test['age'].median():.0f} min={test['age'].min()} max={test['age'].max()}")

print("\n=== GENDER (1=Male, 2=Female) ===")
g_tr = train['gender'].value_counts().sort_index()
g_te = test['gender'].value_counts().sort_index()
print(f"Train: Male={g_tr.get(1,0)} Female={g_tr.get(2,0)}")
print(f"Test:  Male={g_te.get(1,0)} Female={g_te.get(2,0)}")

print("\n=== PATIENT STATS ===")
print(f"Train: {train['patient_id'].nunique()} patients, {len(train)} images")
print(f"Test:  {test['patient_id'].nunique()} patients, {len(test)} images")
ipp = train.groupby('patient_id').size()
print(f"Images/patient: min={ipp.min()} median={ipp.median():.0f} max={ipp.max()} mean={ipp.mean():.2f}")
multi = (ipp > 1).sum()
print(f"Multi-image patients: {multi} ({multi/len(ipp)*100:.1f}%)")

print("\n=== LABEL COVERAGE ===")
for col in ['fnac', 'ptc', 'benign_malignant', 'ti_rads']:
    tr_v = train[col].notna().sum()
    te_v = test[col].notna().sum()
    print(f"{col}: train {tr_v}/{len(train)} ({tr_v/len(train)*100:.1f}%) | test {te_v}/{len(test)} ({te_v/len(test)*100:.1f}%)")

print("\n=== TRAIN LABEL DIST ===")
for col in ['fnac', 'ptc', 'benign_malignant', 'ti_rads']:
    vc = train[col].dropna().value_counts().sort_index()
    total = vc.sum()
    print(f"\n{col} ({total} valid):")
    for k, v in vc.items():
        print(f"  {str(k):<20} {v:>6}  ({v/total*100:.1f}%)")

print("\n=== TEST LABEL DIST ===")
for col in ['fnac', 'ptc', 'benign_malignant', 'ti_rads']:
    vc = test[col].dropna().value_counts().sort_index()
    total = vc.sum()
    print(f"\n{col} ({total} valid):")
    for k, v in vc.items():
        print(f"  {str(k):<20} {v:>6}  ({v/total*100:.1f}%)")
