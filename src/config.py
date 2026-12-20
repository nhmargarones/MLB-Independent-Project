"""Project-wide settings: paths, seasons, and the train/test split.

Keeping these in one place means every script agrees on which seasons are in
scope and nobody accidentally trains on the test seasons.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REFERENCE_DIR = ROOT / "data" / "reference"
SQL_DIR = ROOT / "sql"
FIGURES_DIR = ROOT / "reports" / "figures"
RESULTS_DIR = ROOT / "reports" / "results"
DB_PATH = PROCESSED_DIR / "mlb_attendance.db"
DB_URL = f"sqlite:///{DB_PATH}"

# 2011 is downloaded only so that 2012 games can use "last season's win %".
FIRST_SEASON = 2011
LAST_SEASON = 2025
SEASONS = list(range(FIRST_SEASON, LAST_SEASON + 1))

# 2020: no fans at all. 2021: capacity limits for much of the year.
# Both stay in the database (with flags) but are excluded from modeling.
COVID_EXCLUDED = {2020, 2021}
ANALYSIS_SEASONS = [s for s in range(2012, LAST_SEASON + 1) if s not in COVID_EXCLUDED]

# Time-based split: fit on the past, score on the most recent seasons.
TEST_SEASONS = [2024, 2025]
TRAIN_SEASONS = [s for s in ANALYSIS_SEASONS if s not in TEST_SEASONS]

# Retrosheet game logs, mirrored by the Chadwick Baseball Bureau on GitHub.
# (retrosheet.org hosts the same files as zips; the GitHub mirror is plain text.)
GAMELOG_URL = "https://raw.githubusercontent.com/chadwickbureau/retrosheet/master/seasons/{season}/{name}"
PARKS_URL = "https://raw.githubusercontent.com/chadwickbureau/retrosheet/master/reference/ballparks.csv"

for _d in (RAW_DIR, PROCESSED_DIR, FIGURES_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
