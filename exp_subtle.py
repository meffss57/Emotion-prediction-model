import re, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from tokenizers import ByteLevelBPETokenizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack
from sklearn.metrics import f1_score, accuracy_score
from gensim.models import Word2Vec

np.random.seed(0)
df = pd.read_csv("Sentiment_Analysis.csv").drop(columns=["author", "tweet_id"])
c = df["sentiment"].value_counts(); keep = c[c >= 1500].index.tolist()
df = df[df["sentiment"].isin(keep)].reset_index(drop=True)
URL = re.compile(r"http\S+|www\.\S+"); MEN = re.compile(r"@\w+"); WS = re.compile(r"\s+")
def pre(t):
    t = str(t).lower(); t = URL.sub(" urltoken ", t); t = MEN.sub(" ", t)
    t = t.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"')
    return WS.sub(" ", t).strip()
bpe = ByteLevelBPETokenizer(); bpe.train_from_iterator((pre(t) for t in df["content"]), vocab_size=8000, min_frequency=2)
def tok(t): return bpe.encode(pre(t)).tokens
df["clean"] = df["content"].apply(pre); df["bpe"] = df["content"].apply(tok)
df = df[df["bpe"].map(len) > 0].reset_index(drop=True)
tr, te = train_test_split(df, test_size=0.2, stratify=df["sentiment"], random_state=0)
ytr, yte = tr["sentiment"].values, te["sentiment"].values
TP = r"(?u)\b\w\w+\b|[!?]+"

vw = TfidfVectorizer(token_pattern=TP, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
Wtr = hstack([vw.fit_transform(tr["clean"]), vc.fit_transform(tr["clean"])]).tocsr()
Wte = hstack([vw.transform(te["clean"]), vc.transform(te["clean"])]).tocsr()
lex = LogisticRegression(max_iter=2000, C=1, class_weight="balanced").fit(Wtr, ytr)
Plex = lex.predict_proba(Wte); cl = lex.classes_

def emb_model(size, window, epochs):
    w = Word2Vec(sentences=list(tr["bpe"]), vector_size=size, window=window, min_count=2, sg=1, epochs=epochs, workers=1, seed=0)
    def dv(toks):
        x = [w.wv[t] for t in toks if t in w.wv]
        return np.mean(x, axis=0) if x else np.zeros(size)
    Etr = np.vstack(tr["bpe"].map(dv)); Ete = np.vstack(te["bpe"].map(dv))
    sc = StandardScaler().fit(Etr)
    m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Etr), ytr)
    return m.predict_proba(sc.transform(Ete))

Psem = emb_model(100, 5, 10)
Psem_strong = emb_model(150, 8, 25)

# optional pretrained GloVe-twitter (word-level)
Pglove = None
try:
    import gensim.downloader as api
    gv = api.load("glove-twitter-100")
    def gdv(text):
        toks = [w for w in re.findall(r"[a-z!?']+", pre(text)) if w in gv]
        return np.mean([gv[w] for w in toks], axis=0) if toks else np.zeros(gv.vector_size)
    Gtr = np.vstack([gdv(t) for t in tr["content"]]); Gte = np.vstack([gdv(t) for t in te["content"]])
    scg = StandardScaler().fit(Gtr)
    mg = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scg.transform(Gtr), ytr)
    Pglove = mg.predict_proba(scg.transform(Gte))
    print("GloVe-twitter loaded OK")
except Exception as e:
    print("GloVe unavailable:", repr(e)[:120])

lex_conf = Plex.max(1)
thr = np.quantile(lex_conf, 0.33)
hard = lex_conf <= thr   # least-obvious third (keyword model unsure)
def ev(P, name):
    pred = cl[P.argmax(1)]
    o_a, o_f = accuracy_score(yte, pred), f1_score(yte, pred, average="macro")
    h_a, h_f = accuracy_score(yte[hard], pred[hard]), f1_score(yte[hard], pred[hard], average="macro")
    print(f"{name:42} overall acc={o_a:.4f} F1={o_f:.4f} | hard acc={h_a:.4f} F1={h_f:.4f}")

print(f"\nhard (least-obvious) subset: {hard.sum()} tweets, lexical conf <= {thr:.3f}\n")
ev(Plex, "lexical only")
ev(Psem, "semantic w2v only")
ev(0.65 * Plex + 0.35 * Psem, "fixed ensemble 0.65 (current)")
ev(0.5 * Plex + 0.5 * Psem, "fixed ensemble 0.50")
# adaptive: weight on lexical = its own confidence (normalized), so unsure lex -> lean semantic
a = (lex_conf[:, None] - lex_conf.min()) / (lex_conf.max() - lex_conf.min() + 1e-9)
ev(a * Plex + (1 - a) * Psem, "adaptive (w=lex confidence)")
a2 = 0.45 + 0.45 * a
ev(a2 * Plex + (1 - a2) * Psem, "adaptive (0.45..0.90)")
ev(0.65 * Plex + 0.35 * Psem_strong, "fixed 0.65 + STRONG w2v")
a2s = 0.45 + 0.45 * a
ev(a2s * Plex + (1 - a2s) * Psem_strong, "adaptive 0.45..0.90 + STRONG w2v")
if Pglove is not None:
    ev(Pglove, "glove-twitter only")
    ev(0.6 * Plex + 0.4 * Pglove, "fixed 0.6 lex + 0.4 glove")
    ev(0.5 * Plex + 0.25 * Psem + 0.25 * Pglove, "3-way 0.50/0.25/0.25 (w2v+glove)")
    ag = 0.4 + 0.4 * a
    ev(ag * Plex + (1 - ag) * Pglove, "adaptive lex/glove 0.40..0.80")
    ev(a * Plex + (1 - a) * (0.5 * Psem + 0.5 * Pglove), "adaptive lex vs (w2v+glove)")
print("\ndone")
