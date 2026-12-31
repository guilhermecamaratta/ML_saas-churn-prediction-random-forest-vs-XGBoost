"""Download the UCI file, clean its column names and make a reproducible, leak-free split."""
import hashlib
import io
import urllib.request
import zipfile

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from settings import FEATURES, FOLDS, SOURCE_FILE, SOURCE_SHA256, SOURCE_URL, TARGET


def download(folder):
    """Fetch the official ZIP once. The checksum guarantees that every run uses the same rows."""
    path = folder / SOURCE_FILE
    if not path.exists():
        with urllib.request.urlopen(SOURCE_URL, timeout=60) as response:
            content = zipfile.ZipFile(io.BytesIO(response.read())).read(SOURCE_FILE)
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"{path} differs from the expected UCI file. Delete it and run again.")
    return path


def clean(raw):
    """Collapse repeated spaces in the headers, keep the nine inputs and identify equal profiles."""
    table = raw.rename(columns=lambda name: " ".join(name.split()))
    rows = table[FEATURES + [TARGET]].copy()
    if rows.isna().any().any() or not rows[TARGET].isin([0, 1]).all():
        raise ValueError("The file has missing values or an unexpected target.")
    # The source has no customer ID. This one is the row's position in the file.
    rows.insert(0, "customer_id", [f"C{i:04d}" for i in range(1, len(rows) + 1)])
    rows.insert(1, "profile_id", rows.groupby(FEATURES, sort=False).ngroup())
    return rows


def split(rows, seed):
    """Keep identical profiles together and the churn rate similar in the three parts."""
    folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
    names = pd.Series("train", index=rows.index)
    for name, (_, members) in zip(("test", "validation"), folds.split(rows, rows[TARGET], rows.profile_id)):
        names.iloc[members] = name
    return names
