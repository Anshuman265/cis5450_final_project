"""
Modal fan-out for the CIS 5450 kinase-generalization modeling section.

Runs the repeated-split experiment on an A100, one container per model fit, and
writes result rows whose schema the notebook's resume loop reads directly:

    dataset, split, repeat, model, arm, n_train, n_test, fit_s, rmse, r2
    dataset, split, repeat, model, arm, n_train, n_test, fit_s, auc     (classification)

Usage
-----
    modal run modal_kinase.py::prep          # download CSVs + featurize (CPU, once)
    modal run modal_kinase.py::main          # the full GPU fan-out
    modal run modal_kinase.py::fetch         # copy result CSVs out of the Volume

Everything expensive is cached on the Volume, so a re-run skips what is done.
"""

import json
import os
import time
from pathlib import Path

import modal

APP = modal.App("cis5450-kinase")
VOL = modal.Volume.from_name("cis5450-kinase", create_if_missing=True)
VOL_ROOT = "/vol"

GPU_TYPE = os.environ.get("KINASE_GPU", "A100")
MAX_CONCURRENT = int(os.environ.get("KINASE_FANOUT", "60"))

IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy==1.26.4",
        "pandas==2.2.3",
        "scipy==1.14.1",
        "scikit-learn==1.5.2",
        "rdkit==2024.3.5",
        "xgboost==2.1.3",
        "torch==2.5.1",
    )
)

# ---------------------------------------------------------------- shared config
PROCESSED_DATA_URL = (
    "https://drive.google.com/uc?export=download&id="
    "1BDiE-Ld1z8tR2684FKtm0HkgidcnUtqT"
)
DATASETS = {
    # label: (csv filename, compound-smiles column, unit-id column)
    "A": ("chembl_37_kinase_clean_median.csv", "canonical_smiles", "molregno"),
    "B": ("chembl_37_kinase_similarity_median.csv", "representative_smiles", "similarity_cluster_id"),
}
MEAN_FILES = {
    "A": "chembl_37_kinase_clean_mean.csv",
    "B": "chembl_37_kinase_similarity_mean.csv",
}

SEED = 0
TEST_FRAC = 0.20
K_REPEATS = 10
CLS_REPEATS = 10
MORGAN_RADIUS = 2
MORGAN_BITS = 2048
ACTIVE_CUTOFF = 6.0

# Fixed hyperparameters, identical across every split. This is the experimental
# design: the split is the only thing that varies in the fixed arm.
XGB_FIXED = dict(
    n_estimators=400, max_depth=8, learning_rate=0.08,
    subsample=0.8, colsample_bytree=0.5,
)
# Tuned arm (Task 4c): XGBoost only, selected on an inner grouped validation split.
XGB_GRID = [
    dict(max_depth=d, learning_rate=lr)
    for d in (4, 8, 12)
    for lr in (0.05, 0.15)
]
MODEL_ORDER = ["Ridge", "RandomForest", "XGBoost", "MLP"]
CLS_ORDER = ["Logistic", "RandomForest", "XGBoost", "MLP"]


# ============================================================ data preparation
@APP.function(image=IMAGE, volumes={VOL_ROOT: VOL}, cpu=16.0, timeout=60 * 60 * 3)
def prep():
    """Download the shared archive and featurize each dataset once, onto the Volume."""
    import csv as _csv
    import shutil
    import zipfile
    from html.parser import HTMLParser
    from urllib.parse import urlencode, urljoin, urlparse
    from urllib.request import urlopen

    import numpy as np
    import pandas as pd
    import scipy.sparse as sp

    root = Path(VOL_ROOT)
    csv_dir = root / "csvs"
    feat_dir = root / "feat"
    for d in (csv_dir, feat_dir, root / "rows", root / "out"):
        d.mkdir(parents=True, exist_ok=True)

    # ---- CSVs -------------------------------------------------------------
    if not (csv_dir / DATASETS["A"][0]).is_file():
        zpath = root / "processed.zip"
        with urlopen(PROCESSED_DATA_URL, timeout=120) as response:
            if response.headers.get_content_type() == "text/html":
                class _Form(HTMLParser):
                    def __init__(self):
                        super().__init__()
                        self.form = None
                        self.cur = None

                    def handle_starttag(self, tag, attrs):
                        a = dict(attrs)
                        if tag == "form" and self.form is None:
                            self.cur = {"action": a.get("action"), "fields": {}}
                        elif tag == "input" and self.cur is not None and a.get("name"):
                            self.cur["fields"][a["name"]] = a.get("value", "")

                    def handle_endtag(self, tag):
                        if tag == "form" and self.cur is not None:
                            self.form, self.cur = self.cur, None

                parser = _Form()
                parser.feed(response.read().decode("utf-8"))
                url = urljoin(PROCESSED_DATA_URL, parser.form["action"])
                assert urlparse(url).hostname in {
                    "drive.google.com", "drive.usercontent.google.com"
                }, "unexpected download host"
                url = f"{url}?{urlencode(parser.form['fields'])}"
                with urlopen(url, timeout=900) as src, zpath.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            else:
                with zpath.open("wb") as dst:
                    shutil.copyfileobj(response, dst)
        with zipfile.ZipFile(zpath) as archive:
            archive.extractall(csv_dir)
        zpath.unlink(missing_ok=True)
        print("extracted", len(list(csv_dir.glob('*.csv'))), "CSVs")
    VOL.commit()

    # ---- features ---------------------------------------------------------
    from concurrent.futures import ProcessPoolExecutor

    for label, (fname, smiles_col, unit_col) in DATASETS.items():
        out = feat_dir / f"{label}.npz"
        if out.is_file():
            print(f"{label}: features cached")
            continue
        df = pd.read_csv(csv_dir / fname)
        smiles = df[smiles_col].astype(str).to_numpy()
        uniq, row_to_compound = np.unique(smiles, return_inverse=True)
        print(f"{label}: {len(df):,} rows, {len(uniq):,} unique compounds")

        batches = [uniq[i:i + 500].tolist() for i in range(0, len(uniq), 500)]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(_featurize_batch, batches))
        flat = [r for b in results for r in b]
        print(f"{label}: featurized in {time.time() - t0:.0f}s")

        ok = np.array([r is not None for r in flat])
        assert ok.all(), f"{(~ok).sum()} compounds failed to parse"
        desc = np.vstack([r[0] for r in flat]).astype(np.float32)
        rows = np.concatenate([np.full(len(r[1]), i, np.int32) for i, r in enumerate(flat)])
        cols = np.concatenate([r[1] for r in flat]).astype(np.int32)
        fp = sp.csr_matrix(
            (np.ones(len(rows), np.float32), (rows, cols)),
            shape=(len(flat), MORGAN_BITS),
        )

        # Label-free descriptor conditioning: signed log then median imputation.
        desc[~np.isfinite(desc)] = np.nan
        desc = np.sign(desc) * np.log1p(np.abs(desc))
        med = np.nan_to_num(np.nanmedian(desc, axis=0))
        bad_r, bad_c = np.where(np.isnan(desc))
        desc[bad_r, bad_c] = med[bad_c]

        tid_codes, tid_uniq = pd.factorize(df["tid"], sort=True)
        np.savez_compressed(
            out,
            desc=desc,
            fp_data=fp.data, fp_indices=fp.indices, fp_indptr=fp.indptr,
            fp_shape=np.array(fp.shape),
            row_to_compound=row_to_compound.astype(np.int32),
            y=df["pIC50"].to_numpy(np.float32),
            y_cls=df["active"].to_numpy(np.int8),
            y_mean=pd.read_csv(csv_dir / MEAN_FILES[label])["pIC50"].to_numpy(np.float32),
            tid_code=tid_codes.astype(np.int32),
            tid_values=tid_uniq.to_numpy(),
            scaffold_code=pd.factorize(df["scaffold_smiles"])[0].astype(np.int32),
            unit_code=pd.factorize(df[unit_col])[0].astype(np.int32),
            n_measurements=df["n_measurements"].to_numpy(np.int32),
            year=df["year"].to_numpy(np.float32),
            desc_names=np.array(_desc_names(), dtype=object),
        )
        print(f"{label}: desc {desc.shape}, fp {fp.shape}, saved")
        VOL.commit()

    # Small metadata file the notebook reads instead of the feature matrices.
    import rdkit
    meta = {"rdkit_version": rdkit.__version__, "n_descriptors": len(_desc_names()),
            "morgan_bits": MORGAN_BITS, "morgan_radius": MORGAN_RADIUS,
            "include_chirality": False, "datasets": {}}
    for label, (fname, _, _) in DATASETS.items():
        z = np.load(feat_dir / f"{label}.npz", allow_pickle=True)
        n_kin = int(z["tid_code"].max()) + 1
        meta["datasets"][label] = {
            "n_rows": int(len(z["row_to_compound"])),
            "n_compounds": int(z["fp_shape"][0]),
            "n_kinases": n_kin,
            "n_features": int(z["desc"].shape[1]) + MORGAN_BITS + n_kin,
        }
    (root / "out").mkdir(parents=True, exist_ok=True)
    (root / "out" / "features_meta.json").write_text(json.dumps(meta, indent=2))
    VOL.commit()
    print(meta)
    return "prep done"


def _desc_names():
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    return list(Descriptors.CalcMolDescriptors(Chem.MolFromSmiles("CCO")).keys())


def _featurize_batch(smiles_list):
    """217 RDKit descriptors + 2048-bit Morgan (radius 2, includeChirality=False)."""
    import numpy as np
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS, fpSize=MORGAN_BITS, includeChirality=False
    )
    out = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out.append(None)
            continue
        values = Descriptors.CalcMolDescriptors(mol, missingVal=np.nan)
        bits = np.flatnonzero(gen.GetFingerprintAsNumPy(mol)).astype(np.int16)
        out.append((np.array(list(values.values()), dtype=np.float64), bits))
    return out


# ================================================================ GPU workbench
class _Bench:
    """Loads one dataset's features and keeps the dense design matrix on the GPU."""

    _cache = {}

    def __init__(self, label, feat="onehot"):
        import numpy as np
        import scipy.sparse as sp
        import torch

        z = np.load(Path(VOL_ROOT) / "feat" / f"{label}.npz", allow_pickle=True)
        self.label = label
        self.feat = feat
        ci = z["row_to_compound"]
        desc = z["desc"]
        fp = sp.csr_matrix(
            (z["fp_data"], z["fp_indices"], z["fp_indptr"]), shape=tuple(z["fp_shape"])
        )
        self.n = len(ci)
        self.n_desc = desc.shape[1]
        self.desc_names = list(z["desc_names"])
        self.y = torch.tensor(z["y"], dtype=torch.float32, device="cuda")
        self.y_mean = torch.tensor(z["y_mean"], dtype=torch.float32, device="cuda")
        self.y_cls = torch.tensor(z["y_cls"].astype("float32"), device="cuda")
        self.tid_code = z["tid_code"]
        self.tid_values = z["tid_values"]
        self.scaffold_code = z["scaffold_code"]
        self.unit_code = z["unit_code"]
        self.n_meas = z["n_measurements"]
        self.year = z["year"]
        self.fp_compound = fp

        # Dense design matrix, built once per container directly on the GPU.
        # Continuous blocks come first so the train-fold scaler covers them contiguously.
        #   onehot      : [ descriptors | Morgan | kinase one-hot ]   (the main run)
        #   esm         : [ descriptors | ESM-2 | Morgan ]            (one-hot REPLACED)
        #   esm_onehot  : [ descriptors | ESM-2 | Morgan | one-hot ]  (one-hot AUGMENTED)
        n_tgt = int(self.tid_code.max()) + 1
        self.n_target = n_tgt
        esm_mat = None
        if feat in ("esm", "esm_onehot"):
            ez = np.load(Path(VOL_ROOT) / "feat" / "esm.npz")
            lut = {int(t): i for i, t in enumerate(ez["tids"])}
            emb = ez["emb"]
            esm_mat = np.zeros((n_tgt, emb.shape[1]), dtype=np.float32)
            have = np.zeros(n_tgt, dtype=bool)
            for code, tv in enumerate(self.tid_values):
                j = lut.get(int(tv))
                if j is not None:
                    esm_mat[code] = emb[j]
                    have[code] = True
            self.n_esm = emb.shape[1]
            self.esm_missing_targets = int((~have).sum())
            self.esm_missing_rows = int((~have[self.tid_code]).sum())
            print(f"[{label}/{feat}] ESM-2 {emb.shape[1]}-d; "
                  f"{self.esm_missing_targets} of {n_tgt} kinases without an embedding "
                  f"({self.esm_missing_rows} rows, zero-filled)")
        else:
            self.n_esm = 0
            self.esm_missing_targets = self.esm_missing_rows = 0

        use_onehot = feat in ("onehot", "esm_onehot")
        self.n_cont = self.n_desc + self.n_esm
        self.p = self.n_cont + MORGAN_BITS + (n_tgt if use_onehot else 0)
        X = torch.zeros((self.n, self.p), dtype=torch.float32, device="cuda")
        rows_t = torch.tensor(ci, dtype=torch.long, device="cuda")
        X[:, : self.n_desc] = torch.tensor(desc, device="cuda")[rows_t]
        if esm_mat is not None:
            X[:, self.n_desc : self.n_cont] = torch.tensor(esm_mat, device="cuda")[
                torch.tensor(self.tid_code, dtype=torch.long, device="cuda")
            ]
        coo = fp[ci].tocoo()
        X[
            torch.tensor(coo.row, dtype=torch.long, device="cuda"),
            self.n_cont + torch.tensor(coo.col, dtype=torch.long, device="cuda"),
        ] = 1.0
        if use_onehot:
            X[
                torch.arange(self.n, device="cuda"),
                self.n_cont + MORGAN_BITS
                + torch.tensor(self.tid_code, dtype=torch.long, device="cuda"),
            ] = 1.0
        self.X = X
        self.feature_names = (
            self.desc_names
            + [f"esm_{i}" for i in range(self.n_esm)]
            + [f"morgan_{i}" for i in range(MORGAN_BITS)]
            + ([f"target_{v}" for v in self.tid_values] if use_onehot else [])
        )
        print(f"[{label}/{feat}] X = {tuple(X.shape)} on GPU")

    @classmethod
    def get(cls, label, feat="onehot"):
        key = (label, feat)
        if key not in cls._cache:
            cls._cache[key] = cls(label, feat)
        return cls._cache[key]

    # ------------------------------------------------------------- the splits
    def group_key(self, split):
        if split == "scaffold":
            return self.scaffold_code
        if split == "cluster_random":
            return self.unit_code
        if split == "heldout_kinase":
            return self.tid_code
        return None  # random split is row-level, on purpose (see notebook)

    def split(self, split, repeat):
        import numpy as np
        from sklearn.model_selection import GroupShuffleSplit, train_test_split

        seed = SEED + repeat
        if split == "random":
            # Row-level, which is the flawed standard practice we are critiquing.
            return train_test_split(np.arange(self.n), test_size=TEST_FRAC, random_state=seed)
        if split == "scaffold":
            rng = np.random.default_rng(seed)
            g = self.scaffold_code
            uniq, counts = np.unique(g, return_counts=True)
            target = TEST_FRAC * self.n
            small = counts <= 0.5 * target
            cand, cc = uniq[small], counts[small]
            order = rng.permutation(len(cand))
            k = min(int(np.searchsorted(np.cumsum(cc[order]), target)), len(cand) - 1)
            test = np.isin(g, cand[order[: k + 1]])
            return np.where(~test)[0], np.where(test)[0]
        if split == "cluster_random":
            # Random, but grouped by the dataset's own unit: similarity_cluster_id in B,
            # molregno in A. Keeps all of a unit's target-rows on one side, which removes
            # the cross-kinase identity leakage a row-level split leaves open.
            gss = GroupShuffleSplit(n_splits=1, test_size=TEST_FRAC, random_state=seed)
            return next(gss.split(np.zeros(self.n), groups=self.unit_code))
        if split == "heldout_kinase":
            gss = GroupShuffleSplit(n_splits=1, test_size=TEST_FRAC, random_state=seed)
            return next(gss.split(np.zeros(self.n), groups=self.tid_code))
        if split == "time":
            yr = np.nan_to_num(self.year, nan=np.nanmedian(self.year))
            cut = np.quantile(yr, 1 - TEST_FRAC)
            return np.where(yr <= cut)[0], np.where(yr > cut)[0]
        raise ValueError(split)

    def inner_split(self, split, train_idx, repeat):
        """Task 4a: validation carved out of training, respecting the same grouping."""
        import numpy as np
        from sklearn.model_selection import GroupShuffleSplit, train_test_split

        seed = SEED + 1000 + repeat
        g = self.group_key(split)
        if split == "time":
            yr = np.nan_to_num(self.year, nan=np.nanmedian(self.year))[train_idx]
            cut = np.quantile(yr, 0.8)
            return train_idx[yr <= cut], train_idx[yr > cut]
        if g is None:
            a, b = train_test_split(np.arange(len(train_idx)), test_size=0.1, random_state=seed)
            return train_idx[a], train_idx[b]
        gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=seed)
        a, b = next(gss.split(np.zeros(len(train_idx)), groups=g[train_idx]))
        return train_idx[a], train_idx[b]

    # ----------------------------------------------------------- feature views
    def matrix(self, idx, scale_from=None):
        """Rows of the on-GPU design matrix, with descriptors scaled by train stats."""
        import torch

        Xi = self.X[torch.tensor(idx, dtype=torch.long, device="cuda")].clone()
        if scale_from is not None:
            Xi[:, : self.n_cont] /= scale_from
        return Xi

    def desc_scale(self, train_idx):
        """StandardScaler(with_mean=False) on the descriptor block, train fold only."""
        import torch

        block = self.X[torch.tensor(train_idx, dtype=torch.long, device="cuda"), : self.n_cont]
        s = block.std(dim=0)
        s[s == 0] = 1.0
        return s


# ------------------------------------------------------------------ the models
class RidgeGPU:
    """Closed form: solve (XᵀX + λI)w = Xᵀy with torch.linalg.solve."""

    def __init__(self, alpha=10.0):
        self.alpha = alpha

    def fit(self, X, y):
        import torch

        n, p = X.shape
        Xb = torch.cat([X, torch.ones((n, 1), device=X.device)], 1).double()
        A = Xb.T @ Xb
        A += self.alpha * torch.eye(p + 1, device=X.device, dtype=torch.float64)
        A[-1, -1] -= self.alpha  # do not penalize the intercept
        self.w = torch.linalg.solve(A, Xb.T @ y.double())
        return self

    def predict(self, X):
        import torch

        Xb = torch.cat([X, torch.ones((X.shape[0], 1), device=X.device)], 1).double()
        return (Xb @ self.w).float()


class LogisticGPU:
    def __init__(self, C=0.1, epochs=40, batch=4096):
        self.C, self.epochs, self.batch = C, epochs, batch

    def fit(self, X, y):
        import torch

        n, p = X.shape
        self.lin = torch.nn.Linear(p, 1).cuda()
        opt = torch.optim.Adam(self.lin.parameters(), lr=1e-3, weight_decay=1.0 / (self.C * n))
        loss_fn = torch.nn.BCEWithLogitsLoss()
        for _ in range(self.epochs):
            perm = torch.randperm(n, device="cuda")
            for i in range(0, n, self.batch):
                b = perm[i:i + self.batch]
                opt.zero_grad()
                loss_fn(self.lin(X[b]).squeeze(1), y[b]).backward()
                opt.step()
        return self

    def predict_proba(self, X):
        import torch

        with torch.no_grad():
            return torch.sigmoid(self.lin(X).squeeze(1))


class MLPGPU:
    """(512, 128) ReLU, Adam, batch 256, max 60 epochs, early stopping on val_inner."""

    def __init__(self, task="reg", seed=0, patience=8, max_epochs=60, batch=256):
        self.task, self.seed = task, seed
        self.patience, self.max_epochs, self.batch = patience, max_epochs, batch

    def fit(self, X, y, X_val=None, y_val=None):
        import copy

        import torch

        torch.manual_seed(self.seed)
        n, p = X.shape
        self.net = torch.nn.Sequential(
            torch.nn.Linear(p, 512), torch.nn.ReLU(),
            torch.nn.Linear(512, 128), torch.nn.ReLU(),
            torch.nn.Linear(128, 1),
        ).cuda()
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = torch.nn.MSELoss() if self.task == "reg" else torch.nn.BCEWithLogitsLoss()
        best, best_state, bad = float("inf"), None, 0
        for _ in range(self.max_epochs):
            self.net.train()
            perm = torch.randperm(n, device="cuda")
            for i in range(0, n, self.batch):
                b = perm[i:i + self.batch]
                opt.zero_grad()
                loss_fn(self.net(X[b]).squeeze(1), y[b]).backward()
                opt.step()
            if X_val is None:
                continue
            self.net.eval()
            with torch.no_grad():
                v = loss_fn(self.net(X_val).squeeze(1), y_val).item()
            if v < best - 1e-5:
                best, bad = v, 0
                best_state = copy.deepcopy(self.net.state_dict())
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict(self, X):
        import torch

        self.net.eval()
        with torch.no_grad():
            return self.net(X).squeeze(1)

    def predict_proba(self, X):
        import torch

        return torch.sigmoid(self.predict(X))


def _xgb(task, seed, rf_mode=False, **over):
    """XGBoost on the GPU. RF is XGBoost's RF mode, not cuML (see notebook §8.3)."""
    from xgboost import XGBClassifier, XGBRegressor

    if rf_mode:
        params = dict(
            n_estimators=1, num_parallel_tree=100, learning_rate=1.0,
            subsample=0.8, colsample_bynode=0.33, max_depth=12,
        )
    else:
        params = dict(XGB_FIXED)
        params.update(over)
    cls = XGBRegressor if task == "reg" else XGBClassifier
    return cls(device="cuda", tree_method="hist", random_state=seed, **params)


# ====================================================================== one fit
@APP.function(
    image=IMAGE, gpu=GPU_TYPE, volumes={VOL_ROOT: VOL},
    timeout=60 * 60, max_containers=MAX_CONCURRENT, retries=1,
)
def fit_one(spec):
    import numpy as np
    import torch

    label, split, repeat, model, task, arm = (
        spec["dataset"], spec["split"], spec["repeat"],
        spec["model"], spec["task"], spec["arm"],
    )
    feat = spec.get("feat", "onehot")
    # Keep the original key for the one-hot run so the 448 rows already on the Volume
    # still resolve; only the new ESM modes get a suffix.
    key = f"{label}|{split}|{repeat}|{model}|{task}|{arm}"
    if feat != "onehot":
        key += f"|{feat}"
    out_path = Path(VOL_ROOT) / "rows" / (key.replace("|", "__") + ".json")
    if out_path.is_file():
        return json.loads(out_path.read_text())

    bench = _Bench.get(label, feat)
    tr, te = bench.split(split, repeat)
    tr_in, va_in = bench.inner_split(split, tr, repeat)
    y = bench.y if task == "reg" else bench.y_cls
    t0 = time.time()
    chosen = {}

    if model in ("Ridge", "Logistic", "MLP"):
        scale = bench.desc_scale(tr)
        Xtr, Xte = bench.matrix(tr, scale), bench.matrix(te, scale)
        if model == "Ridge":
            est = RidgeGPU().fit(Xtr, y[torch.tensor(tr, device="cuda")])
            pred = est.predict(Xte)
        elif model == "Logistic":
            est = LogisticGPU().fit(Xtr, y[torch.tensor(tr, device="cuda")])
            pred = est.predict_proba(Xte)
        else:
            # Early stopping validates on the grouped inner split (Task 4b).
            Xi, Xv = bench.matrix(tr_in, scale), bench.matrix(va_in, scale)
            est = MLPGPU(task=task, seed=SEED + repeat).fit(
                Xi, y[torch.tensor(tr_in, device="cuda")],
                Xv, y[torch.tensor(va_in, device="cuda")],
            )
            pred = est.predict(Xte) if task == "reg" else est.predict_proba(Xte)
    else:
        # XGBoost trains on the GPU (device="cuda") but ingests host arrays: only the
        # per-split slice crosses to the CPU, never the full design matrix. The torch
        # models above never leave the device.
        Xtr = bench.matrix(tr).cpu().numpy()
        ytr = y[torch.tensor(tr, device="cuda")].cpu().numpy()
        if arm == "tuned" and model == "XGBoost":
            Xi = bench.matrix(tr_in).cpu().numpy()
            Xv = bench.matrix(va_in).cpu().numpy()
            yi = y[torch.tensor(tr_in, device="cuda")].cpu().numpy()
            yv_np = y[torch.tensor(va_in, device="cuda")].cpu().numpy()
            best, best_cfg = float("inf"), None
            for cfg in XGB_GRID:
                m = _xgb(task, SEED + repeat, **cfg).fit(Xi, yi)
                p = m.predict(Xv) if task == "reg" else m.predict_proba(Xv)[:, 1]
                score = float(np.sqrt(((np.asarray(p) - yv_np) ** 2).mean()))
                if score < best:
                    best, best_cfg = score, cfg
            chosen = {f"tuned_{k}": v for k, v in best_cfg.items()}
            del Xi, Xv
            est = _xgb(task, SEED + repeat, **best_cfg).fit(Xtr, ytr)
        elif model == "RandomForest":
            est = _xgb(task, SEED + repeat, rf_mode=True).fit(Xtr, ytr)
        else:
            est = _xgb(task, SEED + repeat).fit(Xtr, ytr)
        del Xtr
        Xte = bench.matrix(te).cpu().numpy()
        pred = est.predict(Xte) if task == "reg" else est.predict_proba(Xte)[:, 1]

    fit_s = round(time.time() - t0, 1)
    p = pred.cpu().numpy() if hasattr(pred, "cpu") else np.asarray(pred)
    row = {
        "dataset": label, "split": split, "repeat": repeat, "model": model,
        "arm": arm, "features": feat,
        "n_train": int(len(tr)), "n_test": int(len(te)), "fit_s": fit_s,
    }
    if task == "reg":
        yt = bench.y[torch.tensor(te, device="cuda")].cpu().numpy()
        row["rmse"] = float(np.sqrt(((p - yt) ** 2).mean()))
        row["r2"] = float(1 - ((p - yt) ** 2).sum() / ((yt - yt.mean()) ** 2).sum())
    else:
        from sklearn.metrics import roc_auc_score

        yt = bench.y_cls[torch.tensor(te, device="cuda")].cpu().numpy()
        row["auc"] = float(roc_auc_score(yt, p)) if len(np.unique(yt)) > 1 else float("nan")
    row.update(chosen)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(row))
    VOL.commit()
    print(key, {k: row[k] for k in row if k in ("rmse", "r2", "auc")}, f"{fit_s}s")
    return row


# ============================================ leakage, breakdown, importance, H2
@APP.function(image=IMAGE, gpu=GPU_TYPE, volumes={VOL_ROOT: VOL}, timeout=60 * 60)
def extras(label):
    """Tanimoto leakage, per-kinase RMSE, XGBoost gain, and the H2 paired test."""
    import numpy as np
    import pandas as pd
    import torch

    bench = _Bench.get(label)
    out = {}

    # ---- leakage: max test->train Tanimoto, chunked matmul on the GPU --------
    ci = np.load(Path(VOL_ROOT) / "feat" / f"{label}.npz")["row_to_compound"]
    fpc = torch.tensor(bench.fp_compound.toarray(), dtype=torch.float32, device="cuda")
    bits = fpc.sum(1)
    sims = {}
    rng = np.random.default_rng(SEED)
    for split in ("random", "scaffold", "heldout_kinase"):
        tr, te = bench.split(split, SEED)
        tr_c = np.unique(ci[tr])
        te_c = np.unique(ci[te])
        samp = rng.choice(te_c, size=min(2000, len(te_c)), replace=False)
        B = fpc[torch.tensor(tr_c, dtype=torch.long, device="cuda")]
        cb = bits[torch.tensor(tr_c, dtype=torch.long, device="cuda")]
        best = []
        for i in range(0, len(samp), 256):
            q = fpc[torch.tensor(samp[i:i + 256], dtype=torch.long, device="cuda")]
            qb = bits[torch.tensor(samp[i:i + 256], dtype=torch.long, device="cuda")]
            inter = q @ B.T
            tan = inter / (qb[:, None] + cb[None, :] - inter + 1e-9)
            best.append(tan.max(1).values.cpu().numpy())
        sims[split] = np.concatenate(best)
    pd.DataFrame({k: pd.Series(v) for k, v in sims.items()}).to_csv(
        Path(VOL_ROOT) / "out" / f"leakage_{label}.csv", index=False
    )
    out["leakage"] = {k: float(np.median(v)) for k, v in sims.items()}

    # ---- per-kinase RMSE breakdown (Task 4d) + XGBoost gain ------------------
    for split in ("random", "scaffold"):
        tr, te = bench.split(split, SEED)
        Xtr = bench.matrix(tr).cpu().numpy()
        ytr = bench.y[torch.tensor(tr, device="cuda")].cpu().numpy()
        est = _xgb("reg", SEED).fit(Xtr, ytr)
        pred = est.predict(bench.matrix(te).cpu().numpy())
        yt = bench.y[torch.tensor(te, device="cuda")].cpu().numpy()
        per = pd.DataFrame({
            "tid": bench.tid_values[bench.tid_code[te]],
            "err2": (pred - yt) ** 2,
            "y": yt,
        }).groupby("tid").agg(n=("err2", "size"), rmse=("err2", lambda e: float(np.sqrt(e.mean()))),
                              y_sd=("y", "std"))
        per["split"] = split
        per.reset_index().to_csv(
            Path(VOL_ROOT) / "out" / f"per_kinase_{label}_{split}.csv", index=False
        )
        if split == "scaffold":
            gain = pd.Series(est.get_booster().get_score(importance_type="gain"))
            gain.index = [bench.feature_names[int(k[1:])] for k in gain.index]
            gain.sort_values(ascending=False).to_csv(
                Path(VOL_ROOT) / "out" / f"xgb_gain_{label}.csv", header=["gain"]
            )

    # ---- H2: mean vs median labels, same single-measurement test rows --------
    tr, te = bench.split("scaffold", SEED)
    te1 = te[bench.n_meas[te] == 1]
    sq = {}
    for strategy, labels in (("median", bench.y), ("mean", bench.y_mean)):
        Xtr = bench.matrix(tr).cpu().numpy()
        lab = labels[torch.tensor(tr, device="cuda")].cpu().numpy()
        est = _xgb("reg", SEED).fit(Xtr, lab)
        pred = est.predict(bench.matrix(te1).cpu().numpy())
        yt = bench.y[torch.tensor(te1, device="cuda")].cpu().numpy()
        sq[strategy] = (pred - yt) ** 2
    pd.DataFrame(sq).to_csv(Path(VOL_ROOT) / "out" / f"h2_sqerr_{label}.csv", index=False)
    out["h2_eval_rows"] = int(len(te1))
    VOL.commit()
    print(label, out)
    return out


# ==================================================================== the plan
def _plan():
    specs = []
    for label in DATASETS:
        for repeat in range(K_REPEATS):
            for split in ("random", "scaffold", "heldout_kinase"):
                for model in MODEL_ORDER:
                    specs.append(dict(dataset=label, split=split, repeat=repeat,
                                      model=model, task="reg", arm="fixed"))
        # Time split is deterministic: one evaluation, not a K=10 arm (Task 5).
        for model in MODEL_ORDER:
            specs.append(dict(dataset=label, split="time", repeat=0,
                              model=model, task="reg", arm="fixed"))
        for repeat in range(CLS_REPEATS):
            for split in ("random", "scaffold"):
                for model in CLS_ORDER:
                    specs.append(dict(dataset=label, split=split, repeat=repeat,
                                      model=model, task="cls", arm="fixed"))
        # Tuned arm: XGBoost only, the two gap arms (Task 4c).
        for repeat in range(K_REPEATS):
            for split in ("random", "scaffold"):
                specs.append(dict(dataset=label, split=split, repeat=repeat,
                                  model="XGBoost", task="reg", arm="tuned"))
    return specs


@APP.function(image=IMAGE, volumes={VOL_ROOT: VOL}, timeout=60 * 60 * 6)
def collect():
    import pandas as pd

    rows = [json.loads(p.read_text()) for p in (Path(VOL_ROOT) / "rows").glob("*.json")]
    rows = [r for r in rows if r["repeat"] != 99]  # drop smoke-test rows
    df = pd.DataFrame(rows)
    out = Path(VOL_ROOT) / "out"
    out.mkdir(parents=True, exist_ok=True)
    # The notebook's resume loop reads these three files. results_regression.csv and
    # results_tuned.csv carry exactly the agreed schema; the classification file
    # swaps auc for rmse/r2. `arm` never reaches a CSV -- it chooses the file.
    key = ["dataset", "split", "repeat", "model"]
    base = key + ["n_train", "n_test", "fit_s"]
    if "features" not in df.columns:
        df["features"] = "onehot"
    df["features"] = df["features"].fillna("onehot")
    # Task 7(a) rows live in their own file, keyed by feature block.
    esm = df[df.features != "onehot"]
    if len(esm) and "rmse" in esm:
        esm_r = esm[esm.rmse.notna()]
        if len(esm_r):
            esm_r[base + ["features", "rmse", "r2"]].sort_values(
                ["features"] + key).to_csv(out / "results_esm.csv", index=False)
    df = df[df.features == "onehot"]
    reg = df[df.get("rmse").notna()] if "rmse" in df else pd.DataFrame()
    if len(reg):
        fixed = reg[reg.arm == "fixed"]
        fixed[base + ["rmse", "r2"]].sort_values(key).to_csv(
            out / "results_regression.csv", index=False
        )
        tuned = reg[reg.arm == "tuned"]
        if len(tuned):
            extra = [c for c in tuned.columns if c.startswith("tuned_")]
            tuned[base + ["rmse", "r2"] + extra].sort_values(key).to_csv(
                out / "results_tuned.csv", index=False
            )
    if "auc" in df:
        cls = df[df.auc.notna()]
        if len(cls):
            cls[base + ["auc"]].sort_values(key).to_csv(
                out / "results_classification.csv", index=False
            )
    VOL.commit()
    return f"collected {len(df)} rows"


@APP.local_entrypoint()
def main():
    print(prep.remote())
    specs = _plan()
    print(f"fanning out {len(specs)} fits on {GPU_TYPE} ({MAX_CONCURRENT} concurrent)")
    done = 0
    for _ in fit_one.map(specs, order_outputs=False):
        done += 1
        if done % 25 == 0:
            print(f"  {done}/{len(specs)}")
    for label in DATASETS:
        print(extras.remote(label))
    print(collect.remote())


@APP.local_entrypoint()
def fetch():
    """Copy every result artifact out of the Volume into ./results/."""
    import subprocess

    dest = Path("results")
    dest.mkdir(exist_ok=True)
    # One file at a time: `volume get` with a glob is deprecated, and pulling the whole
    # `out` directory lands it as a nested folder rather than into results/.
    names = [
        "results_regression.csv", "results_classification.csv", "results_tuned.csv",
        "results_esm.csv", "features_meta.json", "kinase_sequences.json",
        "leakage_A.csv", "leakage_B.csv", "h2_sqerr_A.csv", "h2_sqerr_B.csv",
        "xgb_gain_A.csv", "xgb_gain_B.csv",
        "per_kinase_A_random.csv", "per_kinase_A_scaffold.csv",
        "per_kinase_B_random.csv", "per_kinase_B_scaffold.csv",
    ]
    for name in names:
        r = subprocess.run(
            ["modal", "volume", "get", "--force", "cis5450-kinase",
             f"out/{name}", str(dest / name)],
            capture_output=True, text=True)
        if r.returncode != 0:
            print(f"  (not on the volume yet: {name})")
    print("results/ now holds:",
          sorted(p.name for p in Path("results").rglob("*") if p.is_file()))


@APP.local_entrypoint()
def smoke():
    """One fit per model on dataset B, to prove the loop before the full fan-out."""
    specs = [dict(dataset="B", split="scaffold", repeat=99, model=m, task="reg", arm="fixed")
             for m in MODEL_ORDER]
    specs.append(dict(dataset="B", split="scaffold", repeat=99, model="XGBoost",
                      task="reg", arm="tuned"))
    specs.append(dict(dataset="B", split="random", repeat=99, model="Logistic",
                      task="cls", arm="fixed"))
    for row in fit_one.map(specs, order_outputs=False):
        print(row)


@APP.local_entrypoint()
def extras_only(dataset: str = "B"):
    print(extras.remote(dataset))


# ===================================================== Task 7(a): ESM-2 protein features
ESM_IMAGE = IMAGE.pip_install("transformers==4.46.3")
ESM_MODEL = "facebook/esm2_t33_650M_UR50D"


@APP.function(image=IMAGE, volumes={VOL_ROOT: VOL}, cpu=4.0, timeout=60 * 60)
def fetch_sequences():
    """ChEMBL target -> UniProt accession -> sequence + protein-kinase domain bounds.

    The processed CSVs carry no protein sequence, so the held-out-kinase arm needs this
    one external lookup. Cached to the Volume; it runs once.

    UniProt is queried through its batched `stream` endpoint (100 accessions per
    request) rather than one request per protein -- per-protein fetching with 8 workers
    got rate-limited (HTTP 429), and 6 batched requests are both faster and politer.
    """
    import json as _json
    import urllib.parse
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    import pandas as pd

    out = Path(VOL_ROOT) / "out" / "kinase_sequences.json"
    if out.is_file():
        payload = _json.loads(out.read_text())
        print(f"sequences cached: {payload['n_targets']} targets")
        return payload["n_targets"]

    df = pd.read_csv(Path(VOL_ROOT) / "csvs" / DATASETS["A"][0],
                     usecols=["tid", "target_chembl_id"]).drop_duplicates("tid")
    targets = df.to_dict("records")
    print(f"resolving {len(targets)} kinase targets")

    def _get(url, tries=5):
        for attempt in range(tries):
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "research-notebook/1.0"})
                with urllib.request.urlopen(req, timeout=90) as r:
                    return _json.loads(r.read())
            except Exception as exc:
                code = getattr(exc, "code", None)
                if attempt == tries - 1:
                    print(f"  failed {url[:90]}: {exc}")
                    return None
                time.sleep((4.0 if code == 429 else 1.5) * (attempt + 1))

    # 1. ChEMBL target -> UniProt accession (modest concurrency; ChEMBL tolerated this)
    def accession_of(rec):
        d = _get(f"https://www.ebi.ac.uk/chembl/api/data/target/{rec['target_chembl_id']}.json")
        if not d:
            return rec["tid"], None
        accs = [c.get("accession") for c in d.get("target_components", [])
                if c.get("accession")]
        return rec["tid"], (accs[0] if accs else None)

    with ThreadPoolExecutor(max_workers=4) as pool:
        acc_pairs = list(pool.map(accession_of, targets))
    tid_to_acc = {tid: acc for tid, acc in acc_pairs if acc}
    print(f"  {len(tid_to_acc)}/{len(targets)} targets carry a UniProt accession")

    # 2. UniProt in batches of 100
    uniq = sorted(set(tid_to_acc.values()))
    records = {}
    for i in range(0, len(uniq), 100):
        chunk = uniq[i:i + 100]
        url = "https://rest.uniprot.org/uniprotkb/stream?" + urllib.parse.urlencode(
            {"query": " OR ".join(f"accession:{a}" for a in chunk),
             "format": "json", "fields": "accession,sequence,ft_domain"})
        d = _get(url)
        if not d:
            continue
        for e in d.get("results", []):
            seq = e.get("sequence", {}).get("value")
            if not seq:
                continue
            # Prefer the annotated protein-kinase domain: many kinases are large
            # multi-domain proteins, and mean-pooling the whole chain buries the
            # catalytic signal under unrelated domains.
            dom = None
            for f in e.get("features", []):
                if f.get("type") == "Domain" and "protein kinase" in str(
                        f.get("description", "")).lower():
                    a = int(f["location"]["start"]["value"])
                    b = int(f["location"]["end"]["value"])
                    if b > a:
                        dom = (a, b)
                        break
            records[e["primaryAccession"]] = {
                "seq_len": len(seq), "domain": dom,
                "sequence": seq[dom[0] - 1:dom[1]] if dom else seq,
                "used_domain": dom is not None,
            }
        print(f"  UniProt batch {i // 100 + 1}: {len(records)} resolved so far")
        time.sleep(1.0)

    seqs = {}
    for tid, acc in tid_to_acc.items():
        if acc in records:
            seqs[str(tid)] = dict(records[acc], accession=acc)

    n_dom = sum(1 for v in seqs.values() if v["used_domain"])
    payload = {"n_targets": len(seqs), "n_requested": len(targets),
               "n_with_kinase_domain": n_dom, "model": ESM_MODEL, "sequences": seqs}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_json.dumps(payload))
    VOL.commit()
    print(f"resolved {len(seqs)}/{len(targets)} targets; "
          f"{n_dom} had an annotated protein-kinase domain")
    return len(seqs)


@APP.function(image=ESM_IMAGE, gpu=GPU_TYPE, volumes={VOL_ROOT: VOL}, timeout=60 * 60)
def esm_embed():
    """Mean-pooled ESM-2 embedding per kinase, over the kinase domain where annotated."""
    import json as _json

    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    out = Path(VOL_ROOT) / "feat" / "esm.npz"
    if out.is_file():
        print("ESM embeddings cached")
        return "cached"

    payload = _json.loads((Path(VOL_ROOT) / "out" / "kinase_sequences.json").read_text())
    seqs = payload["sequences"]
    tok = AutoTokenizer.from_pretrained(ESM_MODEL)
    model = AutoModel.from_pretrained(ESM_MODEL).cuda().eval().half()

    tids, vecs = [], []
    items = sorted(seqs.items(), key=lambda kv: int(kv[0]))
    for i in range(0, len(items), 4):
        batch = items[i:i + 4]
        enc = tok([v["sequence"][:1022] for _, v in batch],
                  return_tensors="pt", padding=True, truncation=True, max_length=1024)
        enc = {k: v.cuda() for k, v in enc.items()}
        with torch.no_grad():
            h = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).half()
        pooled = (h * mask).sum(1) / mask.sum(1)
        vecs.append(pooled.float().cpu().numpy())
        tids.extend(int(t) for t, _ in batch)
    emb = np.vstack(vecs).astype(np.float32)
    np.savez_compressed(out, tids=np.array(tids, np.int64), emb=emb)
    VOL.commit()
    print(f"ESM-2 embeddings: {emb.shape} over {len(tids)} kinases")
    return str(emb.shape)


@APP.local_entrypoint()
def esm_prep():
    print(fetch_sequences.remote())
    print(esm_embed.remote())


def _esm_plan():
    """Task 7(a). The contrast that matters is held-out-kinase, where a one-hot column
    cannot transfer by construction. Scaffold is included for XGBoost as a check that
    swapping the protein block does not degrade the within-kinase case."""
    specs = []
    for label in DATASETS:
        for feat in ("esm", "esm_onehot"):
            for repeat in range(K_REPEATS):
                for model in ("Ridge", "XGBoost", "MLP"):
                    specs.append(dict(dataset=label, split="heldout_kinase", repeat=repeat,
                                      model=model, task="reg", arm="fixed", feat=feat))
        for repeat in range(K_REPEATS):
            specs.append(dict(dataset=label, split="scaffold", repeat=repeat,
                              model="XGBoost", task="reg", arm="fixed", feat="esm"))
    return specs


@APP.local_entrypoint()
def esm_run():
    print(fetch_sequences.remote())
    print(esm_embed.remote())
    specs = _esm_plan()
    print(f"ESM arm: {len(specs)} fits on {GPU_TYPE}")
    done = 0
    for _ in fit_one.map(specs, order_outputs=False):
        done += 1
        if done % 20 == 0:
            print(f"  {done}/{len(specs)}")
    print(collect.remote())


def _extra_plan():
    """Follow-ups: (2) a unit-grouped random split, isolating cross-kinase identity
    leakage; (4) the esm_onehot control on SEEN kinases, to tell a feature-path bug
    apart from a genuine failure to transfer."""
    specs = []
    for label in DATASETS:
        for repeat in range(K_REPEATS):
            for model in MODEL_ORDER:
                specs.append(dict(dataset=label, split="cluster_random", repeat=repeat,
                                  model=model, task="reg", arm="fixed"))
        for repeat in range(K_REPEATS):
            for model in ("Ridge", "XGBoost", "MLP"):
                specs.append(dict(dataset=label, split="scaffold", repeat=repeat,
                                  model=model, task="reg", arm="fixed", feat="esm_onehot"))
                if model != "XGBoost":      # esm/scaffold/XGBoost already ran
                    specs.append(dict(dataset=label, split="scaffold", repeat=repeat,
                                      model=model, task="reg", arm="fixed", feat="esm"))
    return specs


@APP.local_entrypoint()
def extra_run():
    specs = _extra_plan()
    print(f"follow-up arms: {len(specs)} fits on {GPU_TYPE}")
    done = 0
    for _ in fit_one.map(specs, order_outputs=False):
        done += 1
        if done % 25 == 0:
            print(f"  {done}/{len(specs)}")
    print(collect.remote())
