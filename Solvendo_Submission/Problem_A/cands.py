import time
from collections import defaultdict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn


def _topn(a_text, b_text, top_n, analyzer, ngram, min_df=2, threshold=0.05):
    vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, min_df=min_df, dtype=np.float32,
                          sublinear_tf=True, norm="l2", lowercase=False)
    m = vec.fit_transform(list(a_text) + list(b_text)).tocsr()
    xa, xb = m[:len(a_text)], m[len(a_text):]
    return sp_matmul_topn(xa, xb.T.tocsr(), top_n=top_n, threshold=threshold, sort=True).tocsr()


def build_candidates(a, b, char_top=10, word_top=6, log=print):
    pairs = set()
    t0 = time.perf_counter()
    # exact canonical core
    byc = defaultdict(list)
    for j, v in enumerate(b["_core"].tolist()):
        if v:
            byc[v].append(j)
    for i, v in enumerate(a["_core"].tolist()):
        for j in byc.get(v, ()):
            pairs.add((i, j))
    n_exact = len(pairs)
    for top, an, ng in ((char_top, "char_wb", (3, 5)), (word_top, "word", (1, 1))):
        m = _topn(a["_core"].tolist(), b["_core"].tolist(), top, an, ng).tocoo()
        pairs.update(zip(m.row.tolist(), m.col.tolist()))
    n_text = len(pairs)
    # blocking on full unambiguous date + jurisdiction (catches renamed / badly truncated names)
    def keys(df):
        out = defaultdict(list)
        for i, (jur, opts, yr) in enumerate(zip(df["_jur"].tolist(), df["_dopts"].tolist(), df["_year"].tolist())):
            if jur and len(opts) == 1 and yr:
                out[(jur, yr, opts[0])].append(i)
        return out
    ka, kb = keys(a), keys(b)
    for k, ia in ka.items():
        jb = kb.get(k)
        if jb and len(ia) * len(jb) <= 12:
            for i in ia:
                for j in jb:
                    pairs.add((i, j))
    # shared distinctive first word within the same jurisdiction or city (typo-robust families)
    def fkeys(df, which):
        out = defaultdict(list)
        for i, (core, jur, city) in enumerate(zip(df["_core"].tolist(), df["_jur"].tolist(), df["_city"].tolist())):
            if not core:
                continue
            f = core.split(" ", 1)[0]
            if len(f) < 4:
                continue
            if which == "jur" and jur:
                out[(f, jur)].append(i)
            elif which == "city" and city:
                out[(f, city)].append(i)
        return out
    from rapidfuzz import fuzz, process
    ac_all, bc_all = a["_core"].to_numpy(), b["_core"].to_numpy()
    for which in ("jur", "city"):
        ka2, kb2 = fkeys(a, which), fkeys(b, which)
        pi, pj = [], []
        for k, ia in ka2.items():
            jb = kb2.get(k)
            if jb and len(ia) * len(jb) <= 400:
                for i in ia:
                    for j in jb:
                        pi.append(i); pj.append(j)
        if pi:
            pi = np.asarray(pi); pj = np.asarray(pj)
            sc = process.cpdist(ac_all[pi].tolist(), bc_all[pj].tolist(), scorer=fuzz.ratio,
                                processor=None, workers=1, dtype=np.float32)
            for i, j in zip(pi[sc >= 72].tolist(), pj[sc >= 72].tolist()):
                pairs.add((i, j))
    # same city + same full date (renamed companies)
    def ckeys(df):
        out = defaultdict(list)
        for i, (city, opts, yr) in enumerate(zip(df["_city"].tolist(), df["_dopts"].tolist(), df["_year"].tolist())):
            if city and len(opts) == 1 and yr:
                out[(city, yr, opts[0])].append(i)
        return out
    kc, kd = ckeys(a), ckeys(b)
    for k, ia in kc.items():
        jb = kd.get(k)
        if jb and len(ia) * len(jb) <= 12:
            for i in ia:
                for j in jb:
                    pairs.add((i, j))
    log(f"candidates exact={n_exact:,} text={n_text:,} +date-block={len(pairs):,} ({time.perf_counter()-t0:.1f}s)")
    arr = np.asarray(list(pairs), dtype=np.int32)
    arr = arr[np.lexsort((arr[:, 1], arr[:, 0]))]
    return arr[:, 0], arr[:, 1]
