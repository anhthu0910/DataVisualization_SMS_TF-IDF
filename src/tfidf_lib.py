"""tfidf_lib.py - mọi phân tích đi qua run_analysis() (Research Plan v2, mục 3-4)."""

import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

SEED = 42
DF_MIN = 0.02
N_TOP = 20
TOKEN_MAIN = r"(?u)\b\w[\w']*\b|[£$€!?]" # giữ £ $ € ! ? số, i'm
TOKEN_PLAIN = r"(?u)\b\w[\w']*\b" # C3/C4: bỏ £ ! ?

def make_configs(stopwords):
    """4 cấu hình tiền xử lý. stopwords = danh sách NLTK (không dùng của sklearn)."""
    return {
    "C1": dict(token_pattern=TOKEN_MAIN, stop_words=None, ngram_range=(1, 1)),
    "C2": dict(token_pattern=TOKEN_MAIN, stop_words=None, ngram_range=(1, 2)),
    "C3": dict(token_pattern=TOKEN_PLAIN, stop_words=stopwords, ngram_range=(1, 1)),
    "C4": dict(token_pattern=TOKEN_PLAIN, stop_words=stopwords, ngram_range=(1, 2)),
    }
    
def _col(M, axis=0):
    return np.asarray(M.sum(axis=axis)).ravel()

def compute_table(df, cfg, min_df=5):
    """
    Calculate TF-IDF statistics for each term across Spam and Ham groups.

    Mean TF-IDF is calculated across all messages in each group,
    including messages where the term does not appear.
    """
    # 1. Calculate TF-IDF for the entire dataset
    vec = TfidfVectorizer(
        lowercase=True,
        min_df=min_df,
        sublinear_tf=True,
        norm="l2",
        **cfg
    )

    X = vec.fit_transform(df["text"]).tocsr()

    # 2. Separate Spam and Ham messages
    y = (df["label"] == "spam").to_numpy()

    XS = X[y]
    XH = X[~y]

    nS = XS.shape[0]
    nH = XH.shape[0]

    # 3. Calculate Document Frequency
    kS = _col(XS > 0)
    kH = _col(XH > 0)

    pS = kS / nS
    pH = kH / nH

    # 4. Calculate Mean TF-IDF
    sS = _col(XS)
    sH = _col(XH)

    mS = sS / nS
    mH = sH / nH

    cS = np.divide(sS, kS, out=np.zeros_like(sS, dtype=float), where=kS != 0)
    cH = np.divide(sH, kH, out=np.zeros_like(sH, dtype=float), where=kH != 0)

    # 5. Calculate the difference in Mean TF-IDF
    delta = mS - mH

    d_prev = (pS - pH) * (cS + cH) / 2
    d_int = (cS - cH) * (pS + pH) / 2

    # 6. Create the results table
    tab = pd.DataFrame({
        "term": vec.get_feature_names_out(),
        "idf": vec.idf_,
        "k_S": kS,
        "k_H": kH,
        "DF_S": pS,
        "DF_H": pH,
        "m_S": mS,
        "m_H": mH,
        "c_S": cS,
        "c_H": cH,
        "delta": delta,
        "d_prev": d_prev,
        "d_int": d_int
    })

    return tab, vec, XS, XH

def _view_mask(terms, view):
    s = pd.Series(terms)
    uni = ~s.str.contains(" ")
    if view == "all":
        return np.ones(len(s), dtype=bool)
    if view == "unigram":
        return uni.to_numpy()
    if view == "alpha": # unigram chỉ gồm chữ cái (cho phép dấu ')
        return (uni & s.str.fullmatch(r"[a-z][a-z']*")).to_numpy()
    raise ValueError(view)

def select_top(tab, view="all", n=N_TOP, df_min=DF_MIN):
    """Bước 1: lọc DF >= 2% trong chính lớp. Bước 2: xếp hạng theo delta."""
    ok = tab[_view_mask(tab["term"], view)]
    S = (ok[ok["DF_S"] >= df_min]
        .sort_values(["delta", "term"], ascending=[False, True]).head(n)
        .assign(side="Spam"))
    H = (ok[ok["DF_H"] >= df_min]
        .sort_values(["delta", "term"], ascending=[True, True]).head(n)
        .assign(side="Ham"))
    return pd.concat([S, H], ignore_index=True)

def run_analysis(df, cfg, view="all", min_df=5, return_full=False):
    """
    Main analysis function.
    Input:
        df: DataFrame containing 'label' and 'text'
        cfg: Text preprocessing configuration
        view: 'all', 'unigram', or 'alpha'
        min_df: Minimum document frequency for TF-IDF
        return_full: Whether to return the full term table
    Output:
        Top 20 distinctive terms for Spam and Ham.
    """

    # Calculate TF-IDF statistics
    tab, _, _, _ = compute_table(df, cfg, min_df)

    # Select distinctive terms
    top = select_top(tab, view=view)

    if return_full:
        return top, tab

    return top

def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else np.nan

def jaccard_matrix(sets):
    """sets: dict tên_cấu_hình -> list term."""
    names = list(sets)
    M = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            M.loc[a, b] = jaccard(sets[a], sets[b])
    return M

def show_examples(df, term, label, k=10, seed=SEED):
    """Đọc tin thật chứa term (kiểm tra ngữ cảnh)."""
    mask = df["text"].str.lower().str.contains(re.escape(term), regex=True)
    sub = df[(df["label"] == label) & mask]
    return sub.sample(min(k, len(sub)), random_state=seed)[["text"]]