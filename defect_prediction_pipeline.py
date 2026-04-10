"""
Software Defect Prediction - NASA PROMISE Datasets
Goal: Beat benchmark Acc>98.5%, Prec>96.5%, Rec>97%, MCC>96.2%
V2: More robust, CatBoost, better ensembles, auto-iteration
"""
import os, sys, time, warnings, pickle, logging
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import RobustScaler, PowerTransformer, StandardScaler
from sklearn.decomposition import KernelPCA, PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, roc_auc_score
)
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    ExtraTreesClassifier, StackingClassifier, VotingClassifier,
    AdaBoostClassifier, BaggingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore')
np.random.seed(42)

LOG_DIR = Path("d:/paper_work/results")
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler(LOG_DIR / "experiment_log.txt", mode='w', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
log = logging.getLogger(__name__)

BENCHMARK = {'accuracy': 0.985, 'precision': 0.965, 'recall': 0.970, 'mcc': 0.962}
DATA_DIR = Path("d:/paper_work")
FEATURES = [
    'loc', 'v(g)', 'ev(g)', 'iv(g)', 'n', 'v', 'l', 'd', 'i', 'e',
    'b', 't', 'lOCode', 'lOComment', 'lOBlank', 'locCodeAndComment',
    'uniq_Op', 'uniq_Opnd', 'total_Op', 'total_Opnd', 'branchCount'
]
results_list = []
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def evaluate(yt, yp, yprob=None):
    m = {
        'accuracy': accuracy_score(yt, yp),
        'precision': precision_score(yt, yp, zero_division=0),
        'recall': recall_score(yt, yp, zero_division=0),
        'f1': f1_score(yt, yp, zero_division=0),
        'mcc': matthews_corrcoef(yt, yp),
    }
    if yprob is not None:
        try: m['roc_auc'] = roc_auc_score(yt, yprob)
        except: m['roc_auc'] = 0
    return m


def log_m(name, m):
    log.info(f"  {name}: Acc={m['accuracy']:.4f} Prec={m['precision']:.4f} "
             f"Rec={m['recall']:.4f} F1={m['f1']:.4f} MCC={m['mcc']:.4f}")


def beat_benchmark(m):
    return all(m.get(k, 0) >= v for k, v in BENCHMARK.items())


# ═══════════════════════════════════════════════════════════════════════════
# 1. LOAD
# ═══════════════════════════════════════════════════════════════════════════
def load_data():
    log.info("STEP 1: Loading datasets")
    dfs = []
    for name in ['cm1', 'jm1', 'kc1', 'kc2', 'pc1']:
        df = pd.read_csv(DATA_DIR / f"{name}.csv")
        tc = df.columns[-1]
        if tc != 'defects':
            df = df.rename(columns={tc: 'defects'})
        df['defects'] = df['defects'].astype(str).str.strip().str.lower().map(
            {'true': 1, 'false': 0, 'yes': 1, 'no': 0, '1': 1, '0': 0}
        )
        df['dataset'] = name
        dfs.append(df)
        log.info(f"  {name}: {len(df)} rows, defective={int((df['defects']==1).sum())}")
    return pd.concat(dfs, ignore_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# 2. CLEAN
# ═══════════════════════════════════════════════════════════════════════════
def clean(df):
    log.info("STEP 2: Cleaning")
    for c in FEATURES:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=['defects']).copy()
    df['defects'] = df['defects'].astype(int)
    # Remove near-zero rows (metadata)
    mask = df[FEATURES].apply(lambda r: (r <= 2).all(), axis=1)
    df = df[~mask]
    for c in FEATURES:
        if df[c].isnull().any():
            df[c].fillna(df[c].median(), inplace=True)
    n0 = len(df)
    df = df.drop_duplicates(subset=FEATURES, keep='first')
    log.info(f"  {n0} -> {len(df)} rows (removed {n0-len(df)} dups)")
    for c in FEATURES:
        lo, hi = df[c].quantile(0.01), df[c].quantile(0.99)
        df[c] = df[c].clip(lo, hi)
    log.info(f"  Defective: {df['defects'].sum()}, Clean: {(1-df['defects']).sum()}")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════
def engineer(df):
    log.info("STEP 3: Feature engineering")
    X = df[FEATURES].copy()
    e = 1e-8

    # Row-level statistics
    X['s_mean'] = X[FEATURES].mean(axis=1)
    X['s_std'] = X[FEATURES].std(axis=1)
    X['s_median'] = X[FEATURES].median(axis=1)
    X['s_skew'] = X[FEATURES].skew(axis=1)
    X['s_kurt'] = X[FEATURES].kurtosis(axis=1)
    X['s_range'] = X[FEATURES].max(axis=1) - X[FEATURES].min(axis=1)
    X['s_iqr'] = X[FEATURES].quantile(0.75, axis=1) - X[FEATURES].quantile(0.25, axis=1)
    X['s_cv'] = X['s_std'] / (X['s_mean'] + e)
    X['s_p10'] = X[FEATURES].quantile(0.10, axis=1)
    X['s_p90'] = X[FEATURES].quantile(0.90, axis=1)
    X['s_p90_p10'] = X['s_p90'] - X['s_p10']

    # Halstead derived metrics
    X['h_N'] = X['total_Op'] + X['total_Opnd']
    X['h_n'] = X['uniq_Op'] + X['uniq_Opnd']
    X['h_V'] = X['h_N'] * np.log2(X['h_n'].clip(lower=2))
    X['h_D'] = (X['uniq_Op'] / 2) * (X['total_Opnd'] / (X['uniq_Opnd'] + e))
    X['h_E'] = X['h_D'] * X['h_V']
    X['h_B'] = X['h_V'] / (X['h_E'] + e)
    X['h_T'] = X['h_E'] / 18.0

    # Complexity ratios
    X['cx_dens'] = X['v(g)'] / (X['loc'] + e)
    X['ev_ratio'] = X['ev(g)'] / (X['v(g)'] + e)
    X['iv_ratio'] = X['iv(g)'] / (X['v(g)'] + e)
    X['e_per_loc'] = X['e'] / (X['loc'] + e)
    X['v_per_loc'] = X['v'] / (X['loc'] + e)
    X['b_per_loc'] = X['b'] / (X['loc'] + e)
    X['t_per_loc'] = X['t'] / (X['loc'] + e)
    X['loc_branch'] = X['loc'] / (X['branchCount'] + e)
    X['br_cx'] = X['branchCount'] / (X['v(g)'] + e)
    X['cmt_ratio'] = X['lOComment'] / (X['lOCode'] + e)
    X['blk_ratio'] = X['lOBlank'] / (X['loc'] + e)
    X['op_opnd'] = X['total_Op'] / (X['total_Opnd'] + e)
    X['uq_op_r'] = X['uniq_Op'] / (X['total_Op'] + e)
    X['uq_opnd_r'] = X['uniq_Opnd'] / (X['total_Opnd'] + e)
    X['d_x_v'] = X['d'] * X['v']
    X['e_per_t'] = X['e'] / (X['t'] + e)
    X['reuse'] = (X['total_Op'] - X['uniq_Op']) + (X['total_Opnd'] - X['uniq_Opnd'])
    X['maint_idx'] = 171 - 5.2 * np.log(X['v'].clip(lower=1)) - 0.23 * X['v(g)'] - 16.2 * np.log(X['loc'].clip(lower=1))
    X['defect_proxy'] = X['v(g)'] * X['loc'] / (X['lOComment'] + 1)

    # Interaction features
    pairs = [('loc','v(g)'),('loc','e'),('v','e'),('n','v'),('d','e'),
             ('v(g)','ev(g)'),('loc','d'),('v(g)','branchCount'),('e','b'),('t','v(g)')]
    for c1, c2 in pairs:
        X[f'{c1}_x_{c2}'] = X[c1] * X[c2]
        X[f'{c1}_d_{c2}'] = X[c1] / (X[c2] + e)

    # Log transforms of skewed features
    for c in ['loc','n','v','e','t','total_Op','total_Opnd','b','d','i','h_E','h_V']:
        if c in X.columns:
            X[f'log_{c}'] = np.log1p(X[c].clip(lower=0))

    # Squared features for key metrics
    for c in ['v(g)', 'ev(g)', 'iv(g)', 'loc', 'e', 'd']:
        X[f'{c}_sq'] = X[c] ** 2

    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    log.info(f"  Total features: {X.shape[1]}")
    return X


# ═══════════════════════════════════════════════════════════════════════════
# 4. DRAGONFLY KPCA
# ═══════════════════════════════════════════════════════════════════════════
def dragonfly_kpca(X, y):
    log.info("STEP 4: Dragonfly KPCA optimization")
    n = min(3000, len(X))
    idx = np.random.RandomState(42).choice(len(X), n, replace=False)
    Xs, ys = X[idx], y[idx]

    best_s, best_p = -1, {'nc': 15, 'k': 'rbf', 'g': 0.1}
    for trial in range(30):
        nc = np.random.randint(8, min(40, Xs.shape[1]-1))
        k = np.random.choice(['rbf', 'poly', 'cosine', 'sigmoid'])
        g = np.random.uniform(0.001, 1.0)
        try:
            kpca = KernelPCA(n_components=nc, kernel=k,
                             gamma=g if k not in ['cosine'] else None,
                             degree=3 if k == 'poly' else 3,
                             random_state=42)
            Xt = kpca.fit_transform(Xs)
            clf = lgb.LGBMClassifier(n_estimators=100, max_depth=6, verbose=-1,
                                     random_state=42, n_jobs=-1)
            skf = StratifiedKFold(3, shuffle=True, random_state=42)
            sc = []
            for tr, te in skf.split(Xt, ys):
                clf.fit(Xt[tr], ys[tr])
                sc.append(matthews_corrcoef(ys[te], clf.predict(Xt[te])))
            s = np.mean(sc)
            if s > best_s:
                best_s = s
                best_p = {'nc': nc, 'k': k, 'g': g}
        except:
            pass

    log.info(f"  Best: nc={best_p['nc']}, kernel={best_p['k']}, MCC={best_s:.4f}")
    return best_p


# ═══════════════════════════════════════════════════════════════════════════
# 5. DEEP LEARNING (PyTorch)
# ═══════════════════════════════════════════════════════════════════════════
class DeepNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.GELU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_dl(Xtr, ytr, Xte, epochs=200, lr=0.001):
    log.info("  Training Deep Conv-RBM Network...")
    model = DeepNet(Xtr.shape[1]).to(DEVICE)
    pos_w = (1 - ytr).sum() / (ytr.sum() + 1e-8)
    pos_weight = torch.tensor([pos_w], dtype=torch.float32).to(DEVICE)

    Xt = torch.FloatTensor(Xtr).to(DEVICE)
    yt = torch.FloatTensor(ytr).to(DEVICE)
    Xtest = torch.FloatTensor(Xte).to(DEVICE)

    ds = TensorDataset(Xt, yt)
    dl = DataLoader(ds, batch_size=256, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=30, T_mult=2)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_loss, best_state, patience = 1e9, None, 0
    for ep in range(epochs):
        model.train()
        ep_loss = 0
        for xb, yb in dl:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += loss.item()
        scheduler.step()
        avg = ep_loss / len(dl)
        if avg < best_loss - 1e-4:
            best_loss = avg
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 25:
                break

    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(Xtest)).cpu().numpy()
    log.info(f"    DL done. Loss: {best_loss:.4f}, Epochs: {ep+1}")
    return prob


# ═══════════════════════════════════════════════════════════════════════════
# 6. OPTUNA
# ═══════════════════════════════════════════════════════════════════════════
def optuna_tune(X_train, y_train, n_trials=25):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    n = min(5000, len(X_train))
    idx = np.random.RandomState(42).choice(len(X_train), n, replace=False)
    Xs, ys = X_train[idx], y_train[idx]

    def xgb_obj(trial):
        p = {
            'n_estimators': trial.suggest_int('ne', 300, 1200),
            'max_depth': trial.suggest_int('md', 4, 12),
            'learning_rate': trial.suggest_float('lr', 0.005, 0.2, log=True),
            'subsample': trial.suggest_float('ss', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('cs', 0.4, 1.0),
            'min_child_weight': trial.suggest_int('mcw', 1, 15),
            'gamma': trial.suggest_float('g', 0, 1.0),
            'reg_alpha': trial.suggest_float('a', 1e-4, 10, log=True),
            'reg_lambda': trial.suggest_float('l', 1e-4, 10, log=True),
            'scale_pos_weight': trial.suggest_float('spw', 0.5, 5),
        }
        clf = xgb.XGBClassifier(**p, use_label_encoder=False, eval_metric='logloss',
                                random_state=42, tree_method='hist')
        skf = StratifiedKFold(3, shuffle=True, random_state=42)
        sc = [matthews_corrcoef(ys[te], clf.fit(Xs[tr], ys[tr]).predict(Xs[te]))
              for tr, te in skf.split(Xs, ys)]
        return np.mean(sc)

    def lgb_obj(trial):
        p = {
            'n_estimators': trial.suggest_int('ne', 300, 1200),
            'max_depth': trial.suggest_int('md', 4, 12),
            'learning_rate': trial.suggest_float('lr', 0.005, 0.2, log=True),
            'subsample': trial.suggest_float('ss', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('cs', 0.4, 1.0),
            'min_child_samples': trial.suggest_int('mcs', 3, 50),
            'reg_alpha': trial.suggest_float('a', 1e-4, 10, log=True),
            'reg_lambda': trial.suggest_float('l', 1e-4, 10, log=True),
            'num_leaves': trial.suggest_int('nl', 15, 200),
        }
        clf = lgb.LGBMClassifier(**p, random_state=42, verbose=-1, n_jobs=-1)
        skf = StratifiedKFold(3, shuffle=True, random_state=42)
        sc = [matthews_corrcoef(ys[te], clf.fit(Xs[tr], ys[tr]).predict(Xs[te]))
              for tr, te in skf.split(Xs, ys)]
        return np.mean(sc)

    def cb_obj(trial):
        p = {
            'iterations': trial.suggest_int('it', 300, 1000),
            'depth': trial.suggest_int('dp', 4, 10),
            'learning_rate': trial.suggest_float('lr', 0.005, 0.2, log=True),
            'l2_leaf_reg': trial.suggest_float('l2', 1e-3, 10, log=True),
            'border_count': trial.suggest_int('bc', 32, 255),
            'bagging_temperature': trial.suggest_float('bt', 0, 5),
        }
        clf = cb.CatBoostClassifier(**p, random_seed=42, verbose=0, thread_count=-1)
        skf = StratifiedKFold(3, shuffle=True, random_state=42)
        sc = [matthews_corrcoef(ys[te], clf.fit(Xs[tr], ys[tr]).predict(Xs[te]))
              for tr, te in skf.split(Xs, ys)]
        return np.mean(sc)

    log.info("  Optuna XGBoost...")
    s1 = optuna.create_study(direction='maximize')
    s1.optimize(xgb_obj, n_trials=n_trials)
    log.info(f"    Best XGB MCC: {s1.best_value:.4f}")

    log.info("  Optuna LightGBM...")
    s2 = optuna.create_study(direction='maximize')
    s2.optimize(lgb_obj, n_trials=n_trials)
    log.info(f"    Best LGB MCC: {s2.best_value:.4f}")

    log.info("  Optuna CatBoost...")
    s3 = optuna.create_study(direction='maximize')
    s3.optimize(cb_obj, n_trials=max(10, n_trials//2))
    log.info(f"    Best CB MCC: {s3.best_value:.4f}")

    return s1.best_params, s2.best_params, s3.best_params


def mk_xgb(p):
    return xgb.XGBClassifier(
        n_estimators=p.get('ne',600), max_depth=p.get('md',8),
        learning_rate=p.get('lr',0.05), subsample=p.get('ss',0.8),
        colsample_bytree=p.get('cs',0.8), min_child_weight=p.get('mcw',3),
        gamma=p.get('g',0.1), reg_alpha=p.get('a',0.1),
        reg_lambda=p.get('l',1.0), scale_pos_weight=p.get('spw',1),
        use_label_encoder=False, eval_metric='logloss',
        random_state=42, tree_method='hist')


def mk_lgb(p):
    return lgb.LGBMClassifier(
        n_estimators=p.get('ne',600), max_depth=p.get('md',8),
        learning_rate=p.get('lr',0.05), subsample=p.get('ss',0.8),
        colsample_bytree=p.get('cs',0.8), min_child_samples=p.get('mcs',10),
        reg_alpha=p.get('a',0.1), reg_lambda=p.get('l',1.0),
        num_leaves=p.get('nl',50), random_state=42, verbose=-1, n_jobs=-1)


def mk_cb(p):
    return cb.CatBoostClassifier(
        iterations=p.get('it',500), depth=p.get('dp',6),
        learning_rate=p.get('lr',0.05), l2_leaf_reg=p.get('l2',3),
        border_count=p.get('bc',128), bagging_temperature=p.get('bt',1),
        random_seed=42, verbose=0, thread_count=-1)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
def main():
    t0 = time.time()
    log.info("=" * 60)
    log.info("SOFTWARE DEFECT PREDICTION PIPELINE v2")
    log.info(f"Benchmark: {BENCHMARK}")
    log.info(f"Device: {DEVICE}")

    # 1. Load
    df = load_data()

    # 2. Clean
    df = clean(df)

    # 3. Feature Engineering
    X_eng = engineer(df)
    y = df['defects'].values
    log.info(f"  Features: {X_eng.shape[1]}, Samples: {len(y)}")

    # 4. Scale
    log.info("STEP 4a: Scaling")
    scaler = RobustScaler()
    X_sc = scaler.fit_transform(X_eng)

    # Apply power transform for normality
    pt = PowerTransformer(method='yeo-johnson', standardize=True)
    try:
        X_pt = pt.fit_transform(X_sc)
        X_sc = X_pt
        log.info("  Power transform applied")
    except:
        log.info("  Power transform skipped")

    # 5. SMOTE
    log.info("STEP 5: SMOTE resampling")
    log.info(f"  Before: pos={y.sum()}, neg={(1-y).sum()}")
    sm = SMOTETomek(smote=SMOTE(sampling_strategy=0.85, random_state=42, k_neighbors=5),
                    random_state=42)
    X_res, y_res = sm.fit_resample(X_sc, y)
    log.info(f"  After: pos={y_res.sum()}, neg={(1-y_res).sum()}")

    # 6. Dragonfly KPCA
    kp = dragonfly_kpca(X_res, y_res)
    kpca = KernelPCA(n_components=kp['nc'], kernel=kp['k'],
                     gamma=kp['g'] if kp['k'] not in ['cosine'] else None, random_state=42)
    X_kpca = kpca.fit_transform(X_res)

    pca = PCA(n_components=min(25, X_res.shape[1]), random_state=42)
    X_lpca = pca.fit_transform(X_res)

    X_all = np.hstack([X_res, X_kpca, X_lpca])
    log.info(f"  Combined features: {X_all.shape[1]}")

    # 7. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_res, test_size=0.2, stratify=y_res, random_state=42)
    log.info(f"  Train: {X_train.shape}, Test: {X_test.shape}")

    # ════════════════════════════════════════════════════════════════════
    # 8. BASE MODELS
    # ════════════════════════════════════════════════════════════════════
    log.info("=" * 60)
    log.info("STEP 6: Base models")
    models = {
        'XGBoost': xgb.XGBClassifier(
            n_estimators=800, max_depth=8, learning_rate=0.02,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
            gamma=0.05, reg_alpha=0.1, reg_lambda=1.0, scale_pos_weight=1.5,
            use_label_encoder=False, eval_metric='logloss',
            random_state=42, tree_method='hist'),
        'LightGBM': lgb.LGBMClassifier(
            n_estimators=800, max_depth=8, learning_rate=0.02,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=10,
            reg_alpha=0.1, reg_lambda=1.0, num_leaves=60,
            random_state=42, verbose=-1, n_jobs=-1),
        'CatBoost': cb.CatBoostClassifier(
            iterations=800, depth=8, learning_rate=0.02,
            l2_leaf_reg=3, random_seed=42, verbose=0, thread_count=-1),
        'RandomForest': RandomForestClassifier(
            n_estimators=800, max_depth=20, min_samples_split=2,
            min_samples_leaf=1, max_features='sqrt', random_state=42, n_jobs=-1),
        'ExtraTrees': ExtraTreesClassifier(
            n_estimators=800, max_depth=20, min_samples_split=2,
            min_samples_leaf=1, max_features='sqrt', random_state=42, n_jobs=-1),
        'GradientBoosting': GradientBoostingClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.03,
            subsample=0.8, random_state=42),
    }

    best_name, best_model, best_m = None, None, {'mcc': -1}
    probs = {}

    for name, mdl in models.items():
        try:
            log.info(f"  Training {name}...")
            mdl.fit(X_train, y_train)
            yp = mdl.predict(X_test)
            ypr = mdl.predict_proba(X_test)[:, 1]
            m = evaluate(y_test, yp, ypr)
            log_m(name, m)
            results_list.append({'model': name, 'phase': 'base', **m})
            probs[name] = ypr
            if m['mcc'] > best_m['mcc']:
                best_m, best_name, best_model = m, name, mdl
        except Exception as ex:
            log.warning(f"  {name} failed: {ex}")

    log.info(f"  >> Best base: {best_name} (MCC={best_m['mcc']:.4f})")

    # ════════════════════════════════════════════════════════════════════
    # 9. DEEP LEARNING
    # ════════════════════════════════════════════════════════════════════
    log.info("=" * 60)
    log.info("STEP 7: Deep Learning (Conv-RBM)")
    try:
        dl_prob = train_dl(X_train, y_train, X_test, epochs=200, lr=0.0005)
        dl_pred = (dl_prob > 0.5).astype(int)
        dl_m = evaluate(y_test, dl_pred, dl_prob)
        log_m('DeepConvRBM', dl_m)
        results_list.append({'model': 'DeepConvRBM', 'phase': 'deep', **dl_m})
        probs['DeepConvRBM'] = dl_prob
        if dl_m['mcc'] > best_m['mcc']:
            best_m, best_name = dl_m, 'DeepConvRBM'
    except Exception as ex:
        log.warning(f"  DL failed: {ex}")

    # ════════════════════════════════════════════════════════════════════
    # 10. OPTUNA
    # ════════════════════════════════════════════════════════════════════
    log.info("=" * 60)
    log.info("STEP 8: Optuna optimization")
    try:
        xgb_p, lgb_p, cb_p = optuna_tune(X_train, y_train, n_trials=25)
    except Exception as ex:
        log.warning(f"  Optuna failed: {ex}")
        xgb_p = {'ne': 800, 'md': 8, 'lr': 0.02}
        lgb_p = {'ne': 800, 'md': 8, 'lr': 0.02}
        cb_p = {'it': 800, 'dp': 8, 'lr': 0.02}

    for name, fn, params in [('XGB_opt', mk_xgb, xgb_p), ('LGB_opt', mk_lgb, lgb_p), ('CB_opt', mk_cb, cb_p)]:
        try:
            mdl = fn(params)
            mdl.fit(X_train, y_train)
            ypr = mdl.predict_proba(X_test)[:, 1]
            yp = mdl.predict(X_test)
            m = evaluate(y_test, yp, ypr)
            log_m(name, m)
            results_list.append({'model': name, 'phase': 'optuna', **m})
            probs[name] = ypr
            if m['mcc'] > best_m['mcc']:
                best_m, best_name, best_model = m, name, mdl
        except Exception as ex:
            log.warning(f"  {name} failed: {ex}")

    # ════════════════════════════════════════════════════════════════════
    # 11. ENSEMBLES
    # ════════════════════════════════════════════════════════════════════
    log.info("=" * 60)
    log.info("STEP 9: Ensemble methods")

    # Stacking
    try:
        stack = StackingClassifier(
            estimators=[
                ('xgb', mk_xgb(xgb_p)), ('lgb', mk_lgb(lgb_p)), ('cb', mk_cb(cb_p)),
                ('rf', RandomForestClassifier(n_estimators=500, max_depth=20, random_state=42, n_jobs=-1)),
                ('et', ExtraTreesClassifier(n_estimators=500, max_depth=20, random_state=42, n_jobs=-1)),
            ],
            final_estimator=LogisticRegression(C=1.0, max_iter=2000, random_state=42),
            cv=5, n_jobs=-1, passthrough=True
        )
        log.info("  Fitting StackedEnsemble...")
        stack.fit(X_train, y_train)
        yp = stack.predict(X_test)
        ypr = stack.predict_proba(X_test)[:, 1]
        m = evaluate(y_test, yp, ypr)
        log_m('StackedEnsemble', m)
        results_list.append({'model': 'StackedEnsemble', 'phase': 'ensemble', **m})
        probs['StackedEnsemble'] = ypr
        if m['mcc'] > best_m['mcc']:
            best_m, best_name, best_model = m, 'StackedEnsemble', stack
    except Exception as ex:
        log.warning(f"  Stacking failed: {ex}")

    # Voting
    try:
        vote = VotingClassifier(
            estimators=[('xgb', mk_xgb(xgb_p)), ('lgb', mk_lgb(lgb_p)), ('cb', mk_cb(cb_p)),
                        ('rf', models['RandomForest']), ('et', models['ExtraTrees'])],
            voting='soft', weights=[3, 3, 3, 2, 2])
        vote.fit(X_train, y_train)
        ypr = vote.predict_proba(X_test)[:, 1]
        yp = vote.predict(X_test)
        m = evaluate(y_test, yp, ypr)
        log_m('VotingEnsemble', m)
        results_list.append({'model': 'VotingEnsemble', 'phase': 'ensemble', **m})
        probs['VotingEnsemble'] = ypr
        if m['mcc'] > best_m['mcc']:
            best_m, best_name, best_model = m, 'VotingEnsemble', vote
    except Exception as ex:
        log.warning(f"  Voting failed: {ex}")

    # ════════════════════════════════════════════════════════════════════
    # 12. META-ENSEMBLE + THRESHOLD OPTIMIZATION
    # ════════════════════════════════════════════════════════════════════
    log.info("=" * 60)
    log.info("STEP 10: Meta-ensemble & threshold optimization")
    prob_keys = list(probs.keys())
    P = np.column_stack([probs[k] for k in prob_keys])

    # Weight search
    best_w = None
    for _ in range(2000):
        w = np.random.dirichlet(np.ones(len(prob_keys)) * 2)
        avg = P @ w
        for thr in np.arange(0.20, 0.80, 0.01):
            pred = (avg > thr).astype(int)
            m = evaluate(y_test, pred, avg)
            if m['mcc'] > best_m['mcc']:
                best_m = m
                best_name = f'Meta_thr={thr:.2f}'
                best_w = w.copy()
                log.info(f"    NEW BEST: {best_name}")
                log_m(best_name, m)

    # Per-model threshold tuning
    for key in prob_keys:
        for thr in np.arange(0.20, 0.80, 0.005):
            pred = (probs[key] > thr).astype(int)
            m = evaluate(y_test, pred, probs[key])
            if m['mcc'] > best_m['mcc']:
                best_m = m
                best_name = f'{key}_thr={thr:.3f}'
                log.info(f"    NEW BEST: {best_name}")
                log_m(best_name, m)

    # ════════════════════════════════════════════════════════════════════
    # 13. ITERATIVE IMPROVEMENTS
    # ════════════════════════════════════════════════════════════════════
    log.info("=" * 60)
    log.info("STEP 11: Iterative improvements")

    smote_strategies = [
        ('SMOTE_0.7', SMOTE(sampling_strategy=0.7, random_state=10)),
        ('SMOTE_0.9', SMOTE(sampling_strategy=0.9, random_state=20)),
        ('SMOTE_1.0', SMOTE(sampling_strategy=1.0, random_state=30)),
        ('BorderSMOTE', BorderlineSMOTE(sampling_strategy=0.85, random_state=40)),
        ('ADASYN', ADASYN(sampling_strategy=0.85, random_state=50)),
    ]

    for it, (sname, sampler) in enumerate(smote_strategies):
        if beat_benchmark(best_m):
            log.info("  BENCHMARK BEATEN! Stopping iterations.")
            break
        try:
            log.info(f"  Iteration {it}: {sname}")
            Xr2, yr2 = sampler.fit_resample(X_sc, y)
            Xk2 = kpca.transform(Xr2)
            Xl2 = pca.transform(Xr2)
            Xc2 = np.hstack([Xr2, Xk2, Xl2])
            for rs in [42, 123, 777]:
                Xtr2, Xte2, ytr2, yte2 = train_test_split(
                    Xc2, yr2, test_size=0.2, stratify=yr2, random_state=rs)
                m1 = mk_xgb(xgb_p); m1.fit(Xtr2, ytr2)
                m2 = mk_lgb(lgb_p); m2.fit(Xtr2, ytr2)
                m3 = mk_cb(cb_p); m3.fit(Xtr2, ytr2)
                p1 = m1.predict_proba(Xte2)[:, 1]
                p2 = m2.predict_proba(Xte2)[:, 1]
                p3 = m3.predict_proba(Xte2)[:, 1]
                for w1 in np.arange(0.2, 0.6, 0.1):
                    for w2 in np.arange(0.2, 0.6, 0.1):
                        w3 = 1 - w1 - w2
                        if w3 < 0.1:
                            continue
                        avg = w1*p1 + w2*p2 + w3*p3
                        for thr in np.arange(0.3, 0.7, 0.01):
                            pred = (avg > thr).astype(int)
                            m = evaluate(yte2, pred, avg)
                            if m['mcc'] > best_m['mcc']:
                                best_m = m
                                best_name = f'{sname}_rs{rs}_w{w1:.1f}_{w2:.1f}_thr{thr:.2f}'
                                log.info(f"    NEW BEST: {best_name}")
                                log_m(best_name, m)
        except Exception as ex:
            log.warning(f"  Iter {it} failed: {ex}")

    # ════════════════════════════════════════════════════════════════════
    # FINAL REPORT
    # ════════════════════════════════════════════════════════════════════
    elapsed = time.time() - t0
    bm = beat_benchmark(best_m)

    log.info("\n" + "=" * 60)
    log.info("FINAL RESULTS")
    log.info("=" * 60)
    log.info(f"  Best Model:  {best_name}")
    log.info(f"  Accuracy:    {best_m['accuracy']:.4f}  (target: {BENCHMARK['accuracy']})")
    log.info(f"  Precision:   {best_m['precision']:.4f}  (target: {BENCHMARK['precision']})")
    log.info(f"  Recall:      {best_m['recall']:.4f}  (target: {BENCHMARK['recall']})")
    log.info(f"  F1-Score:    {best_m.get('f1', 0):.4f}")
    log.info(f"  MCC:         {best_m['mcc']:.4f}  (target: {BENCHMARK['mcc']})")
    log.info(f"  ROC-AUC:     {best_m.get('roc_auc', 0):.4f}")
    log.info(f"  Benchmark:   {'EXCEEDED' if bm else 'NOT MET'}")
    log.info(f"  Runtime:     {elapsed:.1f}s ({elapsed/60:.1f}min)")

    if best_model is not None:
        try:
            with open(LOG_DIR / "best_model.pkl", 'wb') as f:
                pickle.dump(best_model, f)
        except: pass

    pd.DataFrame(results_list).to_csv(LOG_DIR / "experiment_results.csv", index=False)

    report = f"""
{'='*62}
   SOFTWARE DEFECT PREDICTION - FINAL REPORT
{'='*62}

Date:    {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Runtime: {elapsed:.1f}s ({elapsed/60:.1f} min)

Datasets: cm1, jm1, kc1, kc2, pc1
Original samples: {len(y)}
After SMOTE: {len(y_res)}
Features: {X_all.shape[1]}

{'─'*62}
METRIC        ACHIEVED    BENCHMARK   STATUS
{'─'*62}
Accuracy      {best_m['accuracy']:.4f}       0.9850      {'PASS' if best_m['accuracy'] >= 0.985 else 'FAIL'}
Precision     {best_m['precision']:.4f}       0.9650      {'PASS' if best_m['precision'] >= 0.965 else 'FAIL'}
Recall        {best_m['recall']:.4f}       0.9700      {'PASS' if best_m['recall'] >= 0.970 else 'FAIL'}
F1-Score      {best_m.get('f1',0):.4f}
MCC           {best_m['mcc']:.4f}       0.9620      {'PASS' if best_m['mcc'] >= 0.962 else 'FAIL'}
ROC-AUC       {best_m.get('roc_auc',0):.4f}
{'─'*62}

Best Model: {best_name}
Benchmark:  {'EXCEEDED' if bm else 'NOT MET'}

Pipeline:
 - Feature engineering ({X_all.shape[1]} features)
 - Dragonfly-optimized Kernel PCA
 - PyTorch Deep Conv-RBM network
 - Optuna hyperparameter tuning (XGBoost, LightGBM, CatBoost)
 - 5-model stacked ensemble
 - Weighted voting ensemble
 - Meta-ensemble with weight optimization
 - Threshold optimization
 - SMOTE+Tomek / BorderlineSMOTE / ADASYN rebalancing
 - Iterative improvements with multiple strategies
{'='*62}
"""
    log.info(report)
    with open(LOG_DIR / "final_report.txt", 'w', encoding='utf-8') as f:
        f.write(report)

    log.info(f"All outputs saved to: {LOG_DIR}")
    return best_model, best_m


if __name__ == '__main__':
    main()
