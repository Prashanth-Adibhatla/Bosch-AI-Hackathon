"""Settings of the early-warning system, in one place."""
from __future__ import annotations

import os

import pandas as pd
from dotenv import load_dotenv

from logpulse.parse.pipeline import PROCESSED, ROOT

load_dotenv(ROOT / ".env")

# ---- data and time ----
EVENTS = PROCESSED / "bgl_events.parquet"
LABELS = PROCESSED / "bgl_labels_EVAL_ONLY.parquet"     # read only by train.py and library.py
MODEL = ROOT / "models" / "precursor_forest_bgl.joblib"

WINDOW = pd.Timedelta(minutes=5)        # one row = one midplane in one 5-minute window
LAGS = 3                                # the model sees windows t-2, t-1 and t: the chain
HORIZON = pd.Timedelta(minutes=60)      # "a failure starts within the next hour"
EPISODE_GAP = pd.Timedelta(minutes=30)  # alert lines further apart start a new failure episode
CALM = pd.Timedelta(minutes=30)         # a midplane counts as failing this long after an alert line

# Days counted from the first BGL line. Training, thresholds and the chain library use only days
# before REPLAY_FROM; the live replay starts there, on days the model has never seen.
REPLAY_FROM = 90
FOLDS = 5                         # time blocks for out-of-fold scores (thresholds and library)
TREES = 300

HISTORY = pd.Timedelta(hours=24)        # longest look-back of the system context features

# ---- chain matching and risk ----
# BGL failures are hard to foresee (see docs/ARCHITECTURE.md), so the output is a risk level
# relative to the usual failure rate, never a promise that a failure will happen.
CHAIN_STEPS = 3                   # message types kept per window in a chain
NEIGHBOURS = 10                   # similar past chains looked up per candidate
MIN_SIMILARITY = 0.6              # cosine similarity below this is no match
PRIOR = 5                         # weight of the model's estimate against the neighbours' outcomes
HIGH_LIFT, MEDIUM_LIFT = 3.0, 1.5     # risk level: failure probability as a multiple of the usual rate
QUIET = pd.Timedelta(minutes=30)      # an open warning closes after this long without a new candidate

# ---- database ----
DB_URL = os.environ.get("LOGPULSE_DB_URL", "postgresql://logpulse:logpulse@localhost:55432/logpulse")
EMBED_DIM = 384
