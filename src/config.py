"""Project-wide constants and paths. Every script imports SEED from here."""

from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_SPLITS = ROOT / "data" / "splits"
SKLEARN_CACHE = DATA_RAW / "sklearn_cache"

RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
FACTS = RESULTS / "facts"
LOGS = RESULTS / "logs"
ARTIFACTS = ROOT / "artifacts"

FROZEN_LOCK = ROOT / "FROZEN.lock"
CHECKSUMS = DATA_RAW / "CHECKSUMS.txt"

# Classification dataset: UCI Bank Marketing (id 222), CC BY 4.0
BANK_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
BANK_ZIP = DATA_RAW / "bank+marketing.zip"
BANK_INNER_ZIP = "bank-additional.zip"
BANK_INNER_MEMBER = "bank-additional/bank-additional-full.csv"
BANK_CSV = DATA_RAW / "bank-additional-full.csv"
BANK_SEP = ";"
BANK_TARGET = "y"

# Regression dataset: California Housing (sklearn), target in units of USD 100,000
CALIFORNIA_CSV = DATA_RAW / "california_housing.csv"
CALIFORNIA_TARGET = "MedHouseVal"

DATASETS = ("clf", "reg")
PARTS = ("train", "val", "test")

# Bank Marketing model inputs after the K1 row-level cleaning (duration dropped)
BANK_NUMERIC = [
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]
BANK_CATEGORICAL = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]
BANK_MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
PDAYS_SENTINEL = 999
CLASS_NAMES = ["no", "yes"]
