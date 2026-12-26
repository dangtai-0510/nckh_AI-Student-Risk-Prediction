"""Builds and caches the feature tables of both datasets (cache/data.pkl) and prints the features used at the main cut-offs.
Usage: python data_preprocessing/build_features.py   (data in ./data or in $SAGE_DATA)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_preprocessing.features import prep, get_split

if __name__ == "__main__":
    D = prep(force=True)
    for ds, cut in (("oulad", 28), ("uci", "HK1")):
        tr, te, feats, cat_list, cl = get_split(D, ds, cut)
        print(f"{ds}: {len(tr)} training students, {len(feats)} model features, {len(cl)} clustering features")
