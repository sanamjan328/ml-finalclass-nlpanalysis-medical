"""
Medium-budget full pipeline run.
  Train:  30 000 stratified rows sampled from the official training split
  Eval:   full official val (11 350 rows) + test (19 859 rows)
  RQ2:    5 seeds x 75 evaluations per method (BPSO / GWO / Random)
  RQ3:    5 classifiers, single train -> val/test evaluation
Results -> results/medium_run_summary.csv
"""
from __future__ import annotations
import os, sys, time, warnings, unicodedata
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path
from scipy.special import expit

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.metrics import f1_score, accuracy_score, classification_report
from sklearn.base import BaseEstimator, TransformerMixin

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.trainers import BpeTrainer
    HAS_TOKENIZERS = True
except ImportError:
    HAS_TOKENIZERS = False

warnings.filterwarnings('ignore')

# ─── Config ──────────────────────────────────────────────────────
SEED         = 6601
SAMPLE_TRAIN = 30_000
N_AGENTS     = 5
N_ITERATIONS = 15        # 75 evals per run
N_SEEDS      = 5
K_VAL        = 2000
MAX_FRAC     = 0.10
BIT_PROB     = 0.05
BPE_MERGES   = 3000

ROOT     = Path(__file__).parent.parent.resolve()
SENT_DIR = ROOT / 'rexerr-v1-dataset' / 'ReXErr-sentence-level'
OUT_DIR  = ROOT / 'results'
OUT_DIR.mkdir(exist_ok=True)

TEXT_COL  = 'error_sentence'
LABEL_COL = 'error_present'
TYPE_COL  = 'error_type'
GROUP_COL = 'subject_id'
LABEL_NAMES = {0: 'Unchanged', 1: 'Erroneous', 2: 'Neutral'}

RESULTS = []

def sep(title=''):
    print(f'\n{"─"*65}\n{title}', flush=True)
def pr(msg):
    print(f'  {msg}', flush=True)

def macro_f1(y_true, y_pred, labels=(0,1,2)):
    return float(f1_score(y_true, y_pred, average='macro',
                          labels=list(labels), zero_division=0))

def normalize_text(t):
    return unicodedata.normalize('NFKC', str(t).lower())

class TextNorm(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):   return np.array([normalize_text(t) for t in X])

def text_ceiling(df):
    sub = df[df[TEXT_COL].ne('') & df[LABEL_COL].isin([0,1,2])].copy()
    maj = sub.groupby(TEXT_COL)[LABEL_COL].agg(lambda x: x.mode().iloc[0])
    pred = sub[TEXT_COL].map(maj).to_numpy()
    true = sub[LABEL_COL].to_numpy()
    return float(f1_score(true, pred, average='macro', labels=[0,1,2], zero_division=0))


# ════════════════════════════════════════════════════════════════
# §1  Load data
# ════════════════════════════════════════════════════════════════
sep('§1  Load data')

def load_csv(path, nrows=None):
    df = pd.read_csv(path, nrows=nrows)
    df.columns = [c.strip().lstrip('﻿') for c in df.columns]
    df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors='coerce').fillna(-1).astype(int)
    df[TEXT_COL]  = df[TEXT_COL].fillna('').astype(str).str.strip()
    df[TYPE_COL]  = df[TYPE_COL].fillna('').astype(str).str.strip()
    df[GROUP_COL] = df[GROUP_COL].astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
    return df

def clean(df, is_train=False):
    blank = df[TEXT_COL].eq('')
    work  = df[~blank].copy()
    dup_cols = [c for c in
        ['subject_id','study_id','original_sentence','error_sentence','error_present','error_type']
        if c in work.columns]
    if is_train:
        work = work.drop_duplicates(subset=dup_cols, keep='first')
    else:
        work['exact_duplicate'] = work.duplicated(subset=dup_cols, keep='first')
    return work.reset_index(drop=True)

t0 = time.perf_counter()
raw_tr  = load_csv(SENT_DIR / 'ReXErr-sentence-level_train.csv')
raw_va  = load_csv(SENT_DIR / 'ReXErr-sentence-level_val.csv')
raw_te  = load_csv(SENT_DIR / 'ReXErr-sentence-level_test.csv')
pr(f'CSVs loaded in {time.perf_counter()-t0:.1f}s')

train_full = clean(raw_tr, is_train=True)
val_c      = clean(raw_va, is_train=False)
test_c     = clean(raw_te, is_train=False)

pr(f'Train (full cleaned): {len(train_full):,} rows | {train_full[GROUP_COL].nunique():,} patients')
pr(f'Val   (full):         {len(val_c):,} rows | {val_c[GROUP_COL].nunique():,} patients')
pr(f'Test  (full):         {len(test_c):,} rows | {test_c[GROUP_COL].nunique():,} patients')

# Text-only ceiling
ceil_va = text_ceiling(val_c)
ceil_te = text_ceiling(test_c)
pr(f'Text ceiling — val={ceil_va:.4f}  test={ceil_te:.4f}')

# Stratified sample from train
sss = StratifiedShuffleSplit(n_splits=1, train_size=SAMPLE_TRAIN, random_state=SEED)
idx, _ = next(sss.split(train_full, train_full[LABEL_COL]))
train_s = train_full.iloc[idx].reset_index(drop=True)
pr(f'Train sample:         {len(train_s):,} rows | {train_s[GROUP_COL].nunique():,} patients')
pr(f'Label dist:           {dict(train_s[LABEL_COL].value_counts().sort_index())}')

X_tr   = train_s[TEXT_COL].to_numpy()
y_tr   = train_s[LABEL_COL].to_numpy()
grp_tr = train_s[GROUP_COL].to_numpy()
X_va   = val_c[TEXT_COL].to_numpy();   y_va = val_c[LABEL_COL].to_numpy()
X_te   = test_c[TEXT_COL].to_numpy();  y_te = test_c[LABEL_COL].to_numpy()


# ════════════════════════════════════════════════════════════════
# §2  Text views
# ════════════════════════════════════════════════════════════════
sep('§2  Build text views')

def build_view_a():
    return Pipeline([
        ('norm',  TextNorm()),
        ('tfidf', TfidfVectorizer(analyzer='char_wb', ngram_range=(2,5),
                                   min_df=5, sublinear_tf=True, lowercase=False)),
    ])

if HAS_TOKENIZERS:
    class _BpeCall:
        def __init__(self, model): self.model = model
        def __call__(self, text):  return self.model.encode(text).tokens

    class BpeView(BaseEstimator, TransformerMixin):
        def __init__(self, merges=BPE_MERGES, min_df=5):
            self.merges = merges; self.min_df = min_df
        def fit(self, X, y=None):
            texts = [normalize_text(t) for t in X]
            tok   = Tokenizer(BPE(unk_token='[UNK]'))
            tok.pre_tokenizer = Whitespace()
            trainer = BpeTrainer(vocab_size=self.merges, min_frequency=2,
                                  special_tokens=['[UNK]'], show_progress=False)
            tok.train_from_iterator(texts, trainer=trainer)
            self.tok_ = tok
            self.vec_ = TfidfVectorizer(
                analyzer='word', tokenizer=_BpeCall(tok), token_pattern=None,
                ngram_range=(1,3), min_df=self.min_df, sublinear_tf=True,
                lowercase=False, preprocessor=normalize_text)
            self.vec_.fit(list(X))
            return self
        def transform(self, X): return self.vec_.transform(list(X))
        def get_feature_names_out(self, *_): return self.vec_.get_feature_names_out()
    def build_view_b(): return BpeView()
else:
    def build_view_b():
        return Pipeline([
            ('norm',  TextNorm()),
            ('tfidf', TfidfVectorizer(analyzer='word', ngram_range=(1,3),
                                       min_df=5, sublinear_tf=True, lowercase=False)),
        ])

class ConcatView(BaseEstimator, TransformerMixin):
    def __init__(self, va, vb): self.va = va; self.vb = vb
    def fit(self, X, y=None):   self.va.fit(X); self.vb.fit(X); return self
    def transform(self, X):
        A = self.va.transform(X); B = self.vb.transform(X)
        if sp.issparse(A) and sp.issparse(B): return sp.hstack([A, B], format='csr')
        A = A.toarray() if sp.issparse(A) else A
        B = B.toarray() if sp.issparse(B) else B
        return np.hstack([A, B])

builders = {
    'A': build_view_a,
    'B': build_view_b,
    'C': lambda: ConcatView(build_view_a(), build_view_b()),
}

view_results = {}
for vname, bfn in builders.items():
    pr(f'View {vname} ...', )
    t0 = time.perf_counter()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_f1s = []
    for fold_tr, fold_va in sgkf.split(X_tr, y_tr, grp_tr):
        v = bfn(); v.fit(X_tr[fold_tr])
        Xf_tr = v.transform(X_tr[fold_tr])
        Xf_va = v.transform(X_tr[fold_va])
        clf = LinearSVC(C=1.0, class_weight='balanced',
                        random_state=SEED, max_iter=5000, dual='auto')
        clf.fit(Xf_tr, y_tr[fold_tr])
        fold_f1s.append(macro_f1(y_tr[fold_va], clf.predict(Xf_va)))
    # Feature count on full sample
    _v = bfn(); _v.fit(X_tr)
    n_feats = _v.transform(X_tr).shape[1]
    del _v
    elapsed = time.perf_counter() - t0
    view_results[vname] = {
        'cv_f1': float(np.mean(fold_f1s)), 'cv_std': float(np.std(fold_f1s)),
        'n_feats': n_feats, 'time_s': round(elapsed, 1)
    }
    pr(f'  CV macro-F1 = {np.mean(fold_f1s):.4f} +/- {np.std(fold_f1s):.4f} '
       f' feats={n_feats:,}  ({elapsed:.1f}s)')

best_view = max(view_results, key=lambda v: view_results[v]['cv_f1'])
pr(f'Best view: {best_view}')


# ════════════════════════════════════════════════════════════════
# §3  Chi-squared filter
# ════════════════════════════════════════════════════════════════
sep('§3  Chi-squared filter')

t0 = time.perf_counter()
bv = builders[best_view]()
bv.fit(X_tr)

def _csr(X):
    return X.tocsr() if sp.issparse(X) else sp.csr_matrix(X)

X_full_tr = _csr(bv.transform(X_tr))
X_full_va = _csr(bv.transform(X_va))
X_full_te = _csr(bv.transform(X_te))

k_actual = min(K_VAL, X_full_tr.shape[1])
sel = SelectKBest(chi2, k=k_actual)
X_chi2_tr = _csr(sel.fit_transform(X_full_tr, y_tr))
X_chi2_va = _csr(sel.transform(X_full_va))
X_chi2_te = _csr(sel.transform(X_full_te))
pr(f'View {best_view}: {X_full_tr.shape} -> chi2 k={k_actual} -> {X_chi2_tr.shape}  '
   f'({time.perf_counter()-t0:.1f}s)')
# No SMOTE: .toarray() on TF-IDF uses a lot of memory and adds nothing
# over class_weight='balanced', which the classifiers already set.
pr(f"Train class counts (class_weight='balanced', no SMOTE): "
   f"{dict(pd.Series(y_tr).value_counts().sort_index())}")


# ════════════════════════════════════════════════════════════════
# §4  All-k baseline
# ════════════════════════════════════════════════════════════════
sep('§4  All-k baseline (LinearSVC, all chi2 features, class_weight=balanced)')

clf_allk = LinearSVC(C=1.0, class_weight='balanced',
                     random_state=SEED, max_iter=5000, dual='auto')
t_tr = time.perf_counter()
clf_allk.fit(X_chi2_tr, y_tr)
t_tr = time.perf_counter() - t_tr

for split_name, Xs, ys in [('val', X_chi2_va, y_va), ('test', X_chi2_te, y_te)]:
    preds   = clf_allk.predict(Xs)
    f1_s    = macro_f1(ys, preds)
    acc_s   = accuracy_score(ys, preds)
    pr(f'{split_name:5s}  macro-F1={f1_s:.4f}  acc={acc_s:.4f}  (train={t_tr:.2f}s)')
    RESULTS.append({
        'Classifier': 'LinearSVC', 'View': best_view,
        'Feature sel.': f'All-k (chi2 k={k_actual})',
        'Features': k_actual, 'Frac%': 100.0, 'Split': split_name,
        'Macro-F1': round(f1_s, 4), 'Accuracy': round(acc_s, 4),
        'Train(s)': round(t_tr, 3), 'Infer(ms/1k)': None,
        'Notes': 'baseline, no search'
    })


# ════════════════════════════════════════════════════════════════
# §5  BPSO / GWO / Random
# ════════════════════════════════════════════════════════════════
sep('§5  Feature selection: BPSO / GWO / Random')

def transfer_fn(v, prior=BIT_PROB):
    logit_p = np.log(prior / (1.0 - prior))
    return expit(v + logit_p)

class FitnessEvaluator:
    def __init__(self, X, y, groups, seed):
        self.k = X.shape[1]
        self.max_sel = max(1, int(MAX_FRAC * self.k))
        self.seed = seed
        self._cache = {}
        self.n_calls = self.n_fits = self.n_hits = self.n_infeas = 0
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        fold_tr, fold_va = next(sgkf.split(X, y, groups))
        self._Xtr = X[fold_tr]; self._Xva = X[fold_va]
        self._ytr = y[fold_tr]; self._yva = y[fold_va]

    def evaluate(self, mask):
        mask = np.asarray(mask, dtype=bool)
        sel  = int(mask.sum())
        self.n_calls += 1
        if sel == 0 or sel > self.max_sel:
            self.n_infeas += 1
            return 2.0, None, sel
        key = mask.tobytes()
        if key in self._cache:
            self.n_hits += 1
            f, s = self._cache[key]
            return f, s, sel
        idx = np.where(mask)[0]
        clf = LinearSVC(C=1.0, class_weight='balanced',
                        random_state=self.seed, max_iter=5000, dual='auto')
        clf.fit(self._Xtr[:, idx], self._ytr)
        score   = macro_f1(self._yva, clf.predict(self._Xva[:, idx]))
        fitness = 0.99 * (1.0 - score) + 0.01 * (sel / self.k)
        self.n_fits += 1
        self._cache[key] = (fitness, score)
        return fitness, score, sel


def init_pop(rng, n, k, p=BIT_PROB):
    return (rng.random((n, k)) < p).astype(bool)


def run_bpso(ev):
    k = ev.k; rng = np.random.default_rng(ev.seed)
    pos = init_pop(rng, N_AGENTS, k)
    vel = np.zeros((N_AGENTS, k))
    pb  = pos.copy(); pf = np.full(N_AGENTS, np.inf)
    gb  = None; gf = np.inf
    for it in range(N_ITERATIONS):
        for i in range(N_AGENTS):
            f, _, _ = ev.evaluate(pos[i])
            if f < pf[i]: pf[i] = f; pb[i] = pos[i].copy()
            if f < gf:    gf = f;    gb = pos[i].copy()
        if it + 1 == N_ITERATIONS: break
        r1 = rng.random((N_AGENTS, k)); r2 = rng.random((N_AGENTS, k))
        vel = np.clip(
            0.7 * vel
            + 1.5 * r1 * (pb.astype(float) - pos.astype(float))
            + 1.5 * r2 * (gb.astype(float) - pos.astype(float)),
            -2.0, 2.0)
        pos = rng.random((N_AGENTS, k)) < transfer_fn(vel)
    return gb, gf


def run_gwo(ev):
    k = ev.k; rng = np.random.default_rng(ev.seed)
    pos = init_pop(rng, N_AGENTS, k).astype(float)
    ap = bp = dp = None
    af = bf = df = np.inf
    for it in range(N_ITERATIONS):
        for i in range(N_AGENTS):
            f, _, _ = ev.evaluate(pos[i].astype(bool))
            if f < af:   df, dp = bf, bp; bf, bp = af, ap; af, ap = f, pos[i].copy()
            elif f < bf: df, dp = bf, bp; bf, bp = f, pos[i].copy()
            elif f < df: df, dp = f, pos[i].copy()
        if it + 1 == N_ITERATIONS: break
        a   = 2.0 * (1.0 - (it + 1) / N_ITERATIONS)
        acc = np.zeros_like(pos)
        for ldr in [ap, bp, dp]:
            if ldr is None: continue
            A = 2 * a * rng.random(pos.shape) - a
            C = 2 * rng.random(pos.shape)
            acc += ldr - A * np.abs(C * ldr - pos)
        pos = (rng.random(pos.shape) < transfer_fn(acc / 3.0)).astype(float)
    best = (ap if ap is not None else pos[0]).astype(bool)
    return best, af


def run_random(ev):
    k = ev.k; rng = np.random.default_rng(ev.seed)
    bm = None; bf = np.inf
    for _ in range(N_AGENTS * N_ITERATIONS):
        m = rng.random(k) < BIT_PROB
        f, _, _ = ev.evaluate(m)
        if f < bf: bf = f; bm = m.copy()
    return bm, bf


search_fns = {'BPSO': run_bpso, 'GWO': run_gwo, 'Random': run_random}
rq2_rows   = []

for method, fn in search_fns.items():
    pr(f'\n  {method}:')
    va_f1s = []; te_f1s = []; sels = []
    best_seed_mask = None; best_seed_va = -1

    for si in range(N_SEEDS):
        s  = SEED + si
        ev = FitnessEvaluator(X_chi2_tr, y_tr, grp_tr, seed=s)
        t0 = time.perf_counter()
        bm, bf = fn(ev)
        elapsed = time.perf_counter() - t0

        sel = int(bm.sum()) if bm is not None else 0
        if bm is not None and sel > 0:
            idx = np.where(bm)[0]
            clf = LinearSVC(C=1.0, class_weight='balanced',
                            random_state=s, max_iter=5000, dual='auto')
            clf.fit(X_chi2_tr[:, idx], y_tr)
            f1_va = macro_f1(y_va, clf.predict(X_chi2_va[:, idx]))
            f1_te = macro_f1(y_te, clf.predict(X_chi2_te[:, idx]))
            if f1_va > best_seed_va:
                best_seed_va = f1_va; best_seed_mask = bm.copy()
        else:
            f1_va = f1_te = 0.0

        va_f1s.append(f1_va); te_f1s.append(f1_te); sels.append(sel)
        pr(f'    seed={s}: fit={bf:.4f}  sel={sel:3d}/{K_VAL} ({100*sel/K_VAL:.1f}%)'
           f'  val-F1={f1_va:.4f}  test-F1={f1_te:.4f}  '
           f'({elapsed:.1f}s  fits={ev.n_fits}  cache={ev.n_hits}  infeas={ev.n_infeas})')
        rq2_rows.append({
            'Method': method, 'Seed': s, 'Fitness': round(bf, 5),
            'Selected': sel, 'Frac(%)': round(100*sel/K_VAL, 1),
            'Val-F1': round(f1_va, 4), 'Test-F1': round(f1_te, 4),
            'Time(s)': round(elapsed, 1), 'n_fits': ev.n_fits,
            'n_cache': ev.n_hits, 'n_infeas': ev.n_infeas
        })

    pr(f'    {method} mean -> val={np.mean(va_f1s):.4f}+/-{np.std(va_f1s):.4f} '
       f' test={np.mean(te_f1s):.4f}+/-{np.std(te_f1s):.4f} '
       f' sel={np.mean(sels):.0f} ({100*np.mean(sels)/K_VAL:.1f}%)')

    # Save best seed result
    if best_seed_mask is not None and best_seed_mask.sum() > 0:
        idx_b = np.where(best_seed_mask)[0]
        clf_b = LinearSVC(C=1.0, class_weight='balanced',
                          random_state=SEED, max_iter=5000, dual='auto')
        clf_b.fit(X_chi2_tr[:, idx_b], y_tr)
        for sp_name, Xs, ys in [('val', X_chi2_va, y_va), ('test', X_chi2_te, y_te)]:
            preds_b = clf_b.predict(Xs[:, idx_b])
            RESULTS.append({
                'Classifier': 'LinearSVC', 'View': best_view,
                'Feature sel.': method,
                'Features': int(best_seed_mask.sum()),
                'Frac%': round(100*best_seed_mask.sum()/K_VAL, 1),
                'Split': sp_name,
                'Macro-F1': round(macro_f1(ys, preds_b), 4),
                'Accuracy': round(accuracy_score(ys, preds_b), 4),
                'Train(s)': None, 'Infer(ms/1k)': None,
                'Notes': f'{N_SEEDS} seeds, best val mask'
            })

rq2_df = pd.DataFrame(rq2_rows)

print('\n' + '='*100)
print('RQ2 PER-SEED DETAIL')
print('='*100)
print(rq2_df.to_string(index=False))

agg = rq2_df.groupby('Method').agg(
    Val_F1_mean=('Val-F1','mean'), Val_F1_std=('Val-F1','std'),
    Test_F1_mean=('Test-F1','mean'), Test_F1_std=('Test-F1','std'),
    Sel_mean=('Selected','mean'), Frac_mean=('Frac(%)','mean'),
    Time_mean=('Time(s)','mean')
).round(4)
print('\nRQ2 AGGREGATE:')
print(agg.to_string())


# ════════════════════════════════════════════════════════════════
# §6  Classifier comparison
# ════════════════════════════════════════════════════════════════
sep('§6  Classifier comparison (all chi2 features)')

clfs = {
    'LinearSVC':    LinearSVC(C=1.0, class_weight='balanced',
                               random_state=SEED, max_iter=5000, dual='auto'),
    'LogisticL2':   LogisticRegression(solver='lbfgs', penalty='l2', C=1.0,
                                        class_weight='balanced', max_iter=1000,
                                        random_state=SEED),
    'ComplementNB': ComplementNB(alpha=1.0),
}
if HAS_LGBM:
    clfs['LightGBM'] = LGBMClassifier(
        num_leaves=31, min_child_samples=20, colsample_bytree=0.8,
        learning_rate=0.1, n_estimators=200, class_weight='balanced',
        random_state=SEED, n_jobs=-1, verbosity=-1)

# Majority baseline
maj_lbl = int(pd.Series(y_tr).mode().iloc[0])
for sp_name, ys in [('val', y_va), ('test', y_te)]:
    preds = np.full(len(ys), maj_lbl)
    RESULTS.append({
        'Classifier': 'Majority', 'View': '-', 'Feature sel.': '-',
        'Features': 0, 'Frac%': 0, 'Split': sp_name,
        'Macro-F1': round(macro_f1(ys, preds), 4),
        'Accuracy': round(accuracy_score(ys, preds), 4),
        'Train(s)': 0, 'Infer(ms/1k)': 0, 'Notes': 'reference'
    })

for clf_name, clf in clfs.items():
    # Sparse chi2 TF-IDF. ComplementNB accepts non-negative CSR; no .toarray().
    Xtr_in, ytr_in = X_chi2_tr, y_tr
    Xva_in, Xte_in = X_chi2_va, X_chi2_te

    t0 = time.perf_counter()
    clf.fit(Xtr_in, ytr_in)
    t_train = time.perf_counter() - t0

    for sp_name, Xs, ys in [('val', Xva_in, y_va), ('test', Xte_in, y_te)]:
        # Inference: median of 5 runs
        times_inf = []
        for _ in range(5):
            ti = time.perf_counter()
            preds = clf.predict(Xs)
            times_inf.append(time.perf_counter() - ti)
        preds   = clf.predict(Xs)
        f1_s    = macro_f1(ys, preds)
        acc_s   = accuracy_score(ys, preds)
        infer_ms = float(np.median(times_inf)) * 1000 / len(ys) * 1000
        pr(f'{clf_name:14s} {sp_name:5s}  F1={f1_s:.4f}  acc={acc_s:.4f}  '
           f'train={t_train:.2f}s  infer={infer_ms:.2f}ms/1k')
        RESULTS.append({
            'Classifier': clf_name, 'View': best_view,
            'Feature sel.': f'chi2 k={k_actual}',
            'Features': k_actual, 'Frac%': 100, 'Split': sp_name,
            'Macro-F1': round(f1_s, 4), 'Accuracy': round(acc_s, 4),
            'Train(s)': round(t_train, 3), 'Infer(ms/1k)': round(infer_ms, 3),
            'Notes': 'all chi2 feats'
        })

    # Test-set classification report
    if HAS_LGBM or clf_name == list(clfs.keys())[-1]:
        preds_te = clf.predict(Xte_in)
        print(f'\n  {clf_name} — test classification report:')
        print(classification_report(y_te, preds_te,
                                     target_names=['Unchanged','Erroneous','Neutral'],
                                     digits=4, zero_division=0))


# ════════════════════════════════════════════════════════════════
# §7  Two-stage pipeline
# ════════════════════════════════════════════════════════════════
sep('§7  Two-stage: detector -> error-type')

# Stage 1 detector (sparse chi2 features, class_weight='balanced')
det = LinearSVC(C=1.0, class_weight='balanced',
                random_state=SEED, max_iter=5000, dual='auto')
det.fit(X_chi2_tr, y_tr)

# Stage 2 type classifier
y_type_tr   = train_s[TYPE_COL].to_numpy()
err_tr_mask = y_tr == 1
valid_types  = [t for t, c in
                pd.Series(y_type_tr[err_tr_mask]).value_counts().items() if c >= 3]
keep_tr      = err_tr_mask & np.isin(y_type_tr, valid_types)
typer = LinearSVC(C=1.0, class_weight='balanced',
                  random_state=SEED, max_iter=5000, dual='auto')
typer.fit(X_chi2_tr[keep_tr], y_type_tr[keep_tr])
pr(f'Type classifier: {keep_tr.sum():,} rows, {len(valid_types)} error types')

for sp_name, Xs, ys_det, df_sp in [
        ('val',  X_chi2_va, y_va,  val_c),
        ('test', X_chi2_te, y_te,  test_c)]:
    det_pred  = det.predict(Xs)
    det_f1    = macro_f1(ys_det, det_pred)
    err_mask  = ys_det == 1
    err_recall = float((det_pred[err_mask] == 1).mean()) if err_mask.any() else 0.0
    true_pos  = int(((ys_det == 1) & (det_pred == 1)).sum())
    false_pos = int(((ys_det != 1) & (det_pred == 1)).sum())
    false_neg = int(((ys_det == 1) & (det_pred != 1)).sum())

    # Type F1 on ground-truth erroneous rows
    yt  = df_sp[TYPE_COL].to_numpy()
    gt  = (ys_det == 1) & np.isin(yt, valid_types)
    type_gt = round(float(f1_score(yt[gt], typer.predict(Xs[gt]),
                                    average='macro',
                                    labels=valid_types, zero_division=0)), 4) if gt.sum() > 1 else None

    # Type F1 on flagged rows
    fl  = (det_pred == 1) & np.isin(yt, valid_types)
    type_fl = round(float(f1_score(yt[fl], typer.predict(Xs[fl]),
                                    average='macro',
                                    labels=valid_types, zero_division=0)), 4) if fl.sum() > 1 else None

    pr(f'{sp_name}: det-macro-F1={det_f1:.4f}  err-recall={err_recall:.4f}  '
       f'TP={true_pos}  FP={false_pos}  FN={false_neg}')
    pr(f'  type-GT={type_gt}  type-flagged={type_fl}')
    RESULTS.append({
        'Classifier': 'TwoStage(SVC->SVC)', 'View': best_view,
        'Feature sel.': f'chi2 k={k_actual}', 'Features': k_actual,
        'Frac%': 100, 'Split': sp_name,
        'Macro-F1': round(det_f1, 4), 'Accuracy': None,
        'Train(s)': None, 'Infer(ms/1k)': None,
        'Notes': f'type-GT={type_gt}  type-flag={type_fl}'
    })


# ════════════════════════════════════════════════════════════════
# §8  Final summary table
# ════════════════════════════════════════════════════════════════
sep('§8  Final Summary Table')

summary = pd.DataFrame(RESULTS)

# Add RQ1 CV entries
for vname, vr in view_results.items():
    summary.loc[len(summary)] = {
        'Classifier': 'LinearSVC', 'View': vname,
        'Feature sel.': 'All (no chi2)',
        'Features': vr['n_feats'], 'Frac%': 100, 'Split': 'CV (5-fold)',
        'Macro-F1': round(vr['cv_f1'], 4), 'Accuracy': None,
        'Train(s)': None, 'Infer(ms/1k)': None,
        'Notes': f'CV std={vr["cv_std"]:.4f}  ({vr["time_s"]}s)'
    }

summary = summary.sort_values('Macro-F1', ascending=False, na_position='last')
summary = summary.reset_index(drop=True)

out_csv = OUT_DIR / 'medium_run_summary.csv'
summary.to_csv(out_csv, index=False)

pd.set_option('display.max_columns', 20)
pd.set_option('display.width', 165)
pd.set_option('display.float_format', '{:.4f}'.format)
pd.set_option('display.max_rows', 60)

print('\n' + '='*120)
print(f'FINAL SUMMARY TABLE  —  train sample={SAMPLE_TRAIN:,}  '
      f'eval: val={len(y_va):,}  test={len(y_te):,}')
print(f'Text-only ceiling: val={ceil_va:.4f}  test={ceil_te:.4f}')
print(f'Budget: {N_AGENTS}x{N_ITERATIONS}={N_AGENTS*N_ITERATIONS} evals/run  {N_SEEDS} seeds')
print('='*120)
print(summary[['Classifier','View','Feature sel.','Features','Frac%',
               'Split','Macro-F1','Accuracy','Train(s)','Infer(ms/1k)','Notes']
              ].to_string(index=False))
print(f'\nSaved: {out_csv}')
print('\nDone.')
