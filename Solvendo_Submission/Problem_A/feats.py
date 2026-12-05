import numpy as np
from rapidfuzz import fuzz, process

FEATURES = [
    "core_ratio", "core_sort", "core_set", "core_partial", "plain_ratio",
    "first_ratio", "last_ratio", "first_eq", "len_diff", "ntok_diff", "prefix_trunc",
    "legal_eq", "legal_missing",
    "jur_eq", "jur_missing", "city_ratio", "city_prefix", "city_missing",
    "addr_ratio", "addr_missing",
    "year_eq", "year_missing", "year_diff", "full_eq", "full_conflict", "full_missing",
]


def _cp(left, right, scorer, n):
    valid = np.fromiter((bool(x and y) for x, y in zip(left, right)), dtype=bool, count=n)
    out = np.full(n, np.nan, dtype=np.float32)
    if valid.any():
        out[valid] = process.cpdist(left[valid].tolist(), right[valid].tolist(), scorer=scorer,
                                    processor=None, workers=1, dtype=np.float32) / 100.0
    return out


def build(a, b, ai, bi):
    n = len(ai)
    A = {c: a[c].to_numpy() for c in ["_core", "_plain", "_legal", "_jur", "_city", "_addr", "_year", "_dopts"]}
    B = {c: b[c].to_numpy() for c in A}
    ac, bc = A["_core"][ai], B["_core"][bi]
    F = {}
    F["core_ratio"] = _cp(ac, bc, fuzz.ratio, n)
    F["core_sort"] = _cp(ac, bc, fuzz.token_sort_ratio, n)
    F["core_set"] = _cp(ac, bc, fuzz.token_set_ratio, n)
    F["core_partial"] = _cp(ac, bc, fuzz.partial_ratio, n)
    F["plain_ratio"] = _cp(A["_plain"][ai], B["_plain"][bi], fuzz.ratio, n)
    # first / last token
    af = np.array([x.split(" ", 1)[0] if x else "" for x in ac], dtype=object)
    bf = np.array([x.split(" ", 1)[0] if x else "" for x in bc], dtype=object)
    al = np.array([x.rsplit(" ", 1)[-1] if x else "" for x in ac], dtype=object)
    bl = np.array([x.rsplit(" ", 1)[-1] if x else "" for x in bc], dtype=object)
    F["first_ratio"] = _cp(af, bf, fuzz.ratio, n)
    F["last_ratio"] = _cp(al, bl, fuzz.ratio, n)
    F["first_eq"] = np.where((af != "") & (bf != ""), (af == bf).astype(np.float32), np.nan).astype(np.float32)
    la = np.fromiter((len(x) for x in ac), dtype=np.float32, count=n)
    lb = np.fromiter((len(x) for x in bc), dtype=np.float32, count=n)
    F["len_diff"] = np.abs(la - lb) / np.maximum(1.0, np.maximum(la, lb))
    ta = np.fromiter((x.count(" ") + 1 if x else 0 for x in ac), dtype=np.float32, count=n)
    tb = np.fromiter((x.count(" ") + 1 if x else 0 for x in bc), dtype=np.float32, count=n)
    F["ntok_diff"] = np.abs(ta - tb)
    F["prefix_trunc"] = np.fromiter(
        ((1.0 if (x and y and (x.startswith(y) or y.startswith(x))) else 0.0) for x, y in zip(ac, bc)),
        dtype=np.float32, count=n)
    # legal form
    lga, lgb = A["_legal"][ai], B["_legal"][bi]
    F["legal_missing"] = np.fromiter((0.0 if (x and y) else 1.0 for x, y in zip(lga, lgb)), dtype=np.float32, count=n)
    F["legal_eq"] = np.fromiter(((1.0 if x == y else 0.0) if (x and y) else np.nan for x, y in zip(lga, lgb)),
                                dtype=np.float32, count=n)
    # jurisdiction
    ja, jb = A["_jur"][ai], B["_jur"][bi]
    F["jur_missing"] = np.fromiter((0.0 if (x and y) else 1.0 for x, y in zip(ja, jb)), dtype=np.float32, count=n)
    F["jur_eq"] = np.fromiter(((1.0 if x == y else 0.0) if (x and y) else np.nan for x, y in zip(ja, jb)),
                              dtype=np.float32, count=n)
    # city
    ca, cb = A["_city"][ai], B["_city"][bi]
    F["city_ratio"] = _cp(ca, cb, fuzz.ratio, n)
    F["city_missing"] = np.fromiter((0.0 if (x and y) else 1.0 for x, y in zip(ca, cb)), dtype=np.float32, count=n)
    F["city_prefix"] = np.fromiter(
        (((1.0 if (x.startswith(y) or y.startswith(x)) else 0.0) if (x and y) else np.nan) for x, y in zip(ca, cb)),
        dtype=np.float32, count=n)
    # address
    F["addr_ratio"] = _cp(A["_addr"][ai], B["_addr"][bi], fuzz.ratio, n)
    F["addr_missing"] = np.fromiter((0.0 if (x and y) else 1.0 for x, y in zip(A["_addr"][ai], B["_addr"][bi])),
                                    dtype=np.float32, count=n)
    # dates
    ya, yb = A["_year"][ai].astype(np.int32), B["_year"][bi].astype(np.int32)
    vy = (ya > 0) & (yb > 0)
    F["year_missing"] = (~vy).astype(np.float32)
    F["year_eq"] = np.where(vy, (ya == yb).astype(np.float32), np.nan).astype(np.float32)
    F["year_diff"] = np.where(vy, np.minimum(np.abs(ya - yb), 50), np.nan).astype(np.float32)
    oa, ob = A["_dopts"][ai], B["_dopts"][bi]
    full_eq = np.full(n, np.nan, dtype=np.float32)
    for k in range(n):
        x, y = oa[k], ob[k]
        if x and y and vy[k]:
            full_eq[k] = 1.0 if (ya[k] == yb[k] and set(x) & set(y)) else 0.0
    F["full_eq"] = full_eq
    F["full_conflict"] = np.where(np.isfinite(full_eq), 1.0 - full_eq, np.nan).astype(np.float32)
    F["full_missing"] = (~np.isfinite(full_eq)).astype(np.float32)
    X = np.column_stack([F[c] for c in FEATURES]).astype(np.float32)
    return X
