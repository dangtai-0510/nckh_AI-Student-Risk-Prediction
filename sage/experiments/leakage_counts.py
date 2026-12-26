import os
from _common import *
D = prep(); X = D["XO"][28]
base = pd.read_csv(DATA / "oulad" / "studentInfo.csv")
tr = X[X.year == 2013]; te = X[(X.year == 2014) & (~X.id_student.isin(D["tr_ids"]))]
print("train", len(tr), "test", len(te))
print("rút đúng ngày 28 (train/test):", (tr.date_unregistration == 28).sum(), (te.date_unregistration == 28).sum())
print("đăng ký sau ngày 28 (train/test):", (tr.date_registration > 28).sum(), (te.date_registration > 28).sum())
prior = set(base[base.code_presentation.str[:4] == "2013"].id_student)
print("test SV có bất kỳ bản ghi 2013 nào (kể cả đã rút trước ngày 28):", te.id_student.isin(prior).sum())
print("test: SV có >1 bản ghi trong test:", te.id_student.duplicated(keep=False).sum())
