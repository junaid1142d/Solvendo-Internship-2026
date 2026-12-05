import re, unicodedata
import numpy as np, pandas as pd

ABBR = {
    "intl": "international", "int": "international", "corp": "corporation", "bros": "brothers",
    "tech": "technologies", "technology": "technologies", "pharma": "pharmaceuticals",
    "infra": "infrastructure", "inds": "industries", "ind": "industries", "ent": "enterprises",
    "elec": "electronics", "engg": "engineering", "eng": "engineering", "chem": "chemicals",
    "mfg": "manufacturing", "svcs": "services", "svc": "services", "sys": "systems",
    "grp": "group", "natl": "national", "assoc": "associates", "dev": "development",
    "gbl": "global", "glob": "global", "bro": "brothers",
}
LEGAL = {
    "limited": "ltd", "ltd": "ltd", "pvt": "pvt", "private": "pvt", "p": "pvt",
    "incorporated": "inc", "inc": "inc", "corporation": "inc",
    "company": "co", "co": "co", "plc": "plc", "llc": "llc", "llp": "llp",
    "gmbh": "gmbh", "ag": "ag", "aktiengesellschaft": "ag", "bv": "bv", "nv": "nv",
    "sa": "sa", "sarl": "sarl", "sas": "sas", "spa": "spa", "pte": "pte", "public": "pub",
    "fze": "fze", "fz": "fze", "kk": "kk", "kabushiki": "kk", "kaisha": "kk", "ltda": "ltda",
    "pet": "pte", "tda": "ltda", "gesellschaft": "gmbh",
}
CONNECT = {"and", "of", "the"}
MON = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}


def clean(value):
    if value is None:
        return ""
    s = unicodedata.normalize("NFKD", str(value))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).casefold()
    s = re.sub(r"\bo\s*/\s*s\b", "overseas", s)
    s = s.replace("&", " and ")
    # collapse dotted abbreviations: g.m.b.h. -> gmbh, s.a.r.l -> sarl, n.v. -> nv
    s = re.sub(r"(?<![a-z0-9])((?:[a-z]\s?\.\s?)+[a-z]?)(?![a-z0-9])",
               lambda m: m.group(1).replace(".", "").replace(" ", ""), s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def name_parts(value):
    """(core, legal_code, plain). core = canonical tokens without legal suffix / connectors."""
    toks = clean(value).split()
    plain = " ".join(toks)
    toks = [ABBR.get(t, t) for t in toks]
    legal = []
    while toks and toks[-1] in LEGAL:
        legal.append(LEGAL[toks.pop()])
    while toks and toks[-1] in CONNECT:
        toks.pop()
    core = " ".join(t for t in toks if t not in CONNECT)
    return core, "".join(reversed(legal)), plain


def date_info(value):
    """(year, tuple of possible (month, day) interpretations)"""
    s = str(value or "").strip()
    if not s:
        return 0, ()
    if re.fullmatch(r"\d{4}", s):
        y = int(s)
        return (y, ()) if 1800 <= y <= 2100 else (0, ())
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        y, mo, d = map(int, m.groups())
        return y, ((mo, d),)
    m = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", s)
    if m:
        p, q, y = map(int, m.groups())
        opts = []
        if 1 <= q <= 12 and 1 <= p <= 31:
            opts.append((q, p))      # dd/mm
        if 1 <= p <= 12 and 1 <= q <= 31:
            opts.append((p, q))      # mm/dd
        return y, tuple(dict.fromkeys(opts))
    m = re.fullmatch(r"(\d{1,2})\s+([A-Za-z]{3})[a-z]*\.?,?\s+(\d{4})", s)
    if m and m.group(2).lower() in MON:
        return int(m.group(3)), ((MON[m.group(2).lower()], int(m.group(1))),)
    m = re.fullmatch(r"([A-Za-z]{3})[a-z]*\.?\s+(\d{1,2}),?\s+(\d{4})", s)
    if m and m.group(1).lower() in MON:
        return int(m.group(3)), ((MON[m.group(1).lower()], int(m.group(2))),)
    m = re.search(r"(\d{4})", s)
    return (int(m.group(1)) if m else 0), ()


def load(path, prefix=None):
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    for c in ["name", "jurisdiction", "city", "address_line", "incorporated", "registry_ref"]:
        df[c] = df[c].astype(str).str.strip()
    parts = df["name"].map(name_parts)
    df["_core"] = [p[0] for p in parts]
    df["_legal"] = [p[1] for p in parts]
    df["_plain"] = [p[2] for p in parts]
    df["_city"] = df["city"].map(clean)
    df["_addr"] = df["address_line"].map(clean)
    df["_jur"] = df["jurisdiction"].str.upper()
    di = df["incorporated"].map(date_info)
    df["_year"] = np.array([x[0] for x in di], dtype=np.int32)
    df["_dopts"] = [x[1] for x in di]
    return df
