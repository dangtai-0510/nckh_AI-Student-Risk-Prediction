"""The YAML configurations match the code; feature lists are checked against the data when the data are present."""
from pathlib import Path
import pytest, yaml
from data_preprocessing.config import DATA, FEAT_SEED
from models.alert_rule import Q_MAX_DS

CFG = Path(__file__).resolve().parents[1] / "configs"
load = lambda f: yaml.safe_load(open(CFG / f, encoding="utf-8"))


@pytest.mark.parametrize("f, ds", [("oulad_all_features.yaml", "oulad"), ("oulad_score_free.yaml", "oulad"), ("uci697.yaml", "uci")])
def test_alert_cap_and_ga_settings(f, ds):
    c = load(f)
    assert c["sage"]["alert_rule"]["q_max"] == Q_MAX_DS[ds]
    assert c["sage"]["genetic_weighting"]["population"] == 40 and c["sage"]["genetic_weighting"]["bootstrap_samples"] == 5
    assert c["seeds"]["feature_selection_and_fixed_oulad_clustering"] == FEAT_SEED


@pytest.mark.skipif(not (DATA / "oulad").exists() or not (DATA / "uci_697").exists(), reason="datasets not downloaded")
def test_feature_lists_match_data():
    from data_preprocessing.features import prep, get_split
    D = prep()
    for f, ds, cut in (("oulad_all_features.yaml", "oulad", 28), ("uci697.yaml", "uci", "HK1")):
        c = load(f); tr, te, feats, cat_list, cl = get_split(D, ds, cut)
        assert list(feats) == c["features"]["model"] and list(cl) == c["features"]["clustering"]
    sf = load("oulad_score_free.yaml"); al = load("oulad_all_features.yaml")
    assert sf["features"]["model"] == [x for x in al["features"]["model"] if x not in sf["features"]["removed"]]
