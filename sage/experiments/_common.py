"""Imports every module of the repository into one namespace for the experiment scripts and writes all outputs under results/."""
import sys, os
from pathlib import Path
EXP = Path(__file__).resolve().parent
REPO_ROOT = EXP.parent
sys.path.insert(0, str(REPO_ROOT))
from data_preprocessing.config import *
from data_preprocessing.features import *
from data_preprocessing.uci697 import *
from models.baselines import *
from models.alert_rule import *
from models.grk_means import *
from models.genetic_weighting import *
from models.consensus_clustering import *
from models.sage import *
from experiments.protocol import *
OUTDIR = REPO_ROOT / "results"; OUTDIR.mkdir(exist_ok=True)
os.chdir(OUTDIR)          # every relative output path of the scripts is written under results/
