import os
import re
import json
import numpy as np
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import joblib
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    from tokenizers import ByteLevelBPETokenizer
except ModuleNotFoundError:
    ByteLevelBPETokenizer = None

try:
    from gensim.models import Word2Vec
except ModuleNotFoundError:
    Word2Vec = None

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "app_model")
CSV = os.path.join(HERE, "Sentiment_Analysis.csv")

W_LEX = 0.65            # ensemble weight on the lexical (TF-IDF) model
WORD_PATTERN = r"(?u)\b\w\w+\b|[!?]+"

EMOJI = {
    "neutral": "\U0001F610", "worry": "\U0001F61F", "happiness": "\U0001F604",
    "sadness": "\U0001F622", "love": "❤️", "surprise": "\U0001F62E",
    "fun": "\U0001F929", "relief": "\U0001F60C",
}

URL_RE = re.compile(r"http\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
WS_RE = re.compile(r"\s+")


def pre_clean(text):
    text = str(text).lower()
    text = URL_RE.sub(" urltoken ", text)
    text = MENTION_RE.sub(" ", text)
    text = (text.replace("&amp;", "&").replace("&lt;", "<")
                .replace("&gt;", ">").replace("&quot;", '"'))
    return WS_RE.sub(" ", text).strip()


def document_vector(tokens, w2v):
    vecs = [w2v.wv[t] for t in tokens if t in w2v.wv]
    return np.mean(vecs, axis=0) if vecs else np.zeros(w2v.vector_size)


def train_and_save():
    if ByteLevelBPETokenizer is None or Word2Vec is None:
        raise RuntimeError(
            "Training requires the optional packages 'tokenizers' and 'gensim'. "
            "Install them or provide the saved lexical model artifacts."
        )
    import pandas as pd
    print("No saved model found - training the improved model from the dataset (one-time, ~30s)...")
    df = pd.read_csv(CSV).drop(columns=["author", "tweet_id"])
    counts = df["sentiment"].value_counts()
    keep = counts[counts >= 1500].index.tolist()
    df = df[df["sentiment"].isin(keep)].reset_index(drop=True)

    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator((pre_clean(t) for t in df["content"]), vocab_size=8000, min_frequency=2)

    df["clean_text"] = df["content"].apply(pre_clean)
    df["bpe_tokens"] = df["content"].apply(lambda t: bpe.encode(pre_clean(t)).tokens)
    df = df[df["bpe_tokens"].map(len) > 0].reset_index(drop=True)

    word_vec = TfidfVectorizer(token_pattern=WORD_PATTERN, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
    X_lex = hstack([word_vec.fit_transform(df["clean_text"]),
                    char_vec.fit_transform(df["clean_text"])]).tocsr()
    lex_clf = LogisticRegression(max_iter=2000, C=1, class_weight="balanced").fit(X_lex, df["sentiment"])

    w2v = Word2Vec(sentences=list(df["bpe_tokens"]), vector_size=100, window=5,
                   min_count=2, sg=1, epochs=10, workers=1, seed=0)
    E = np.vstack([document_vector(t, w2v) for t in df["bpe_tokens"]])
    scaler = StandardScaler().fit(E)
    sem_clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scaler.transform(E), df["sentiment"])

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(word_vec, os.path.join(MODEL_DIR, "word_vec.joblib"))
    joblib.dump(char_vec, os.path.join(MODEL_DIR, "char_vec.joblib"))
    joblib.dump(lex_clf, os.path.join(MODEL_DIR, "lex_clf.joblib"))
    joblib.dump(sem_clf, os.path.join(MODEL_DIR, "sem_clf.joblib"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))
    w2v.save(os.path.join(MODEL_DIR, "w2v.model"))
    bpe.save_model(MODEL_DIR)
    print("Trained and saved to", MODEL_DIR)
    return word_vec, char_vec, lex_clf, sem_clf, scaler, w2v, bpe


def load_models():
    lex_need = ["word_vec.joblib", "char_vec.joblib", "lex_clf.joblib"]
    sem_need = ["sem_clf.joblib", "scaler.joblib", "w2v.model", "vocab.json", "merges.txt"]
    if all(os.path.exists(os.path.join(MODEL_DIR, f)) for f in lex_need):
        g = lambda f: joblib.load(os.path.join(MODEL_DIR, f))
        word_vec, char_vec = g("word_vec.joblib"), g("char_vec.joblib")
        lex_clf = g("lex_clf.joblib")
        sem_ready = (
            ByteLevelBPETokenizer is not None
            and Word2Vec is not None
            and all(os.path.exists(os.path.join(MODEL_DIR, f)) for f in sem_need)
        )
        if sem_ready:
            sem_clf, scaler = g("sem_clf.joblib"), g("scaler.joblib")
            w2v = Word2Vec.load(os.path.join(MODEL_DIR, "w2v.model"))
            bpe = ByteLevelBPETokenizer(os.path.join(MODEL_DIR, "vocab.json"),
                                        os.path.join(MODEL_DIR, "merges.txt"))
            print("Loaded saved ensemble model from", MODEL_DIR)
            return word_vec, char_vec, lex_clf, sem_clf, scaler, w2v, bpe
        print("Loaded saved lexical model from", MODEL_DIR)
        print("Optional semantic dependencies not available; using TF-IDF prediction only.")
        return word_vec, char_vec, lex_clf, None, None, None, None
    return train_and_save()


word_vec, char_vec, lex_clf, sem_clf, scaler, w2v, bpe = load_models()
CLASSES = list(lex_clf.classes_)


def _top(proba, n=3):
    order = np.argsort(proba)[::-1][:n]
    return [[CLASSES[i], float(proba[i]), EMOJI.get(CLASSES[i], "")] for i in order]


def predict(text):
    clean = pre_clean(text)
    X_lex = hstack([word_vec.transform([clean]), char_vec.transform([clean])]).tocsr()
    p_lex = lex_clf.predict_proba(X_lex)[0]
    if sem_clf is not None and scaler is not None and w2v is not None and bpe is not None:
        e = scaler.transform(document_vector(bpe.encode(clean).tokens, w2v).reshape(1, -1))
        p_sem = sem_clf.predict_proba(e)[0]
        p_ens = W_LEX * p_lex + (1 - W_LEX) * p_sem
        sem = _top(p_sem)
    else:
        p_ens = p_lex
        sem = []
    ens = _top(p_ens)
    return {
        "primary": {"label": ens[0][0], "conf": ens[0][1], "emoji": ens[0][2]},
        "ensemble": ens,
        "lex": _top(p_lex),
        "sem": sem,
    }


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Twitter Mood Prediction</title>
<style>
 :root{
   --blue:#1689c8;--blue-dark:#006da6;--blue-soft:#d7f4ff;--line:#c7d9e3;
   --ink:#1d1d1f;--muted:#5f6b73;--panel:#ffffff;--page:#bfeeff;--success:#e9f8ef;
 }
 *{box-sizing:border-box}
 body{
   margin:0;min-height:100vh;color:var(--ink);
   font-family:Arial,Helvetica,sans-serif;
   background:
     radial-gradient(circle at 16% 18%,rgba(255,255,255,.72),transparent 20rem),
     linear-gradient(90deg,#b6ebfb 0,#d7f8ff 50%,#aae4f6 100%);
 }
 .topbar{
   height:86px;background:linear-gradient(#0295d5,#0079b3);
   border-bottom:1px solid rgba(0,68,104,.45);box-shadow:0 2px 8px rgba(0,92,132,.28);
 }
 .topbar-inner{
   max-width:1120px;margin:0 auto;height:100%;display:flex;align-items:center;gap:54px;padding:0 24px;
 }
 .brand{display:flex;align-items:center;gap:10px;color:white;font-size:52px;font-weight:800;letter-spacing:-2px;line-height:1}
 .bird{
   width:58px;height:42px;position:relative;display:inline-block;filter:drop-shadow(0 1px 0 rgba(0,0,0,.08));
 }
 .bird:before{
   content:"";position:absolute;inset:7px 6px 4px 2px;background:white;border-radius:50% 52% 48% 50%;
   transform:rotate(-10deg);
 }
 .bird:after{
   content:"";position:absolute;right:0;top:0;border-left:31px solid white;border-top:17px solid transparent;border-bottom:9px solid transparent;
   transform:rotate(-19deg);
 }
 .nav{color:white;font-size:24px;font-weight:700;text-shadow:0 1px 1px rgba(0,0,0,.2)}
 .shell{max-width:1120px;margin:26px auto 0;display:grid;grid-template-columns:340px minmax(0,760px);gap:26px;padding:0 24px 34px}
 .panel{
   background:var(--panel);border:1px solid #aab9c0;border-radius:6px;box-shadow:0 1px 2px rgba(0,0,0,.08);overflow:hidden;
 }
 .profile-head{display:grid;grid-template-columns:76px 1fr;gap:12px;padding:16px}
 .avatar{
   width:70px;height:70px;border-radius:6px;display:grid;place-items:center;overflow:hidden;
   background:linear-gradient(#0e4674,#0c6ea0);border:1px solid #517389;
 }
 .face{
   width:54px;height:54px;border-radius:50% 50% 44% 44%;position:relative;
   background:#d49b5d;box-shadow:inset 0 0 0 3px #111;
 }
 .face:before{
   content:"";position:absolute;left:-4px;right:-4px;top:-6px;height:26px;background:#5b351c;
   border-radius:50% 50% 35% 35%;border:3px solid #111;border-bottom:0;
 }
 .face:after{
   content:"";position:absolute;left:-9px;right:-9px;bottom:-17px;height:22px;background:#c84244;
   border-radius:18px 18px 0 0;border:3px solid #111;
 }
 .profile h2,.tweet-name{margin:0;font-size:24px;line-height:1.05}
 .handle{color:#555;font-size:20px}
 .stats{display:grid;grid-template-columns:1fr 1fr 1fr;border-top:1px solid #d6d6d6;border-bottom:1px solid #d6d6d6;padding:16px 12px}
 .stat{padding-left:5px;border-right:1px solid #d5d5d5}
 .stat:last-child{border-right:0}
 .stat strong{display:block;font-size:24px}
 .stat span{font-size:18px}
 .joined{padding:12px 16px;color:#12627e;font-size:18px;border-bottom:1px solid #d6d6d6}
 .trends{padding:15px 16px 18px}
 .trends h3{font-size:26px;margin:0 0 4px}
 .trends a{display:block;color:#075a78;font-size:22px;line-height:1.45;text-decoration:none}
 .composer{padding:16px;background:linear-gradient(#fff,#f8f8f8)}
 .composer h1{font-size:32px;margin:0 0 10px;line-height:1.1}
 textarea{
   width:100%;min-height:98px;border:1px solid #35a6d2;border-radius:5px;resize:vertical;
   padding:10px 12px;font-size:22px;line-height:1.3;outline:none;box-shadow:0 0 5px rgba(0,147,203,.35);
 }
 textarea:focus{border-color:#0b8fc7;box-shadow:0 0 0 3px rgba(11,143,199,.18)}
 .composer-actions{display:flex;align-items:center;justify-content:flex-end;gap:16px;margin-top:12px}
 .counter{font-size:16px;color:#687982;margin-right:auto}
 .or{font-size:20px;color:#555}
 button{
   min-width:112px;border:1px solid #096c9e;border-radius:7px;padding:10px 20px;
   color:white;font-size:22px;font-weight:800;text-shadow:0 -1px 0 rgba(0,0,0,.25);
   background:linear-gradient(#55b6e7,#167fb8);box-shadow:inset 0 1px 0 rgba(255,255,255,.35);cursor:pointer;
 }
 button:hover{background:linear-gradient(#6bc4ef,#1b8fc9)}
 button:disabled{opacity:.62;cursor:default}
 .notification{
   display:none;margin:14px 16px 0;padding:13px 15px;border:1px solid #8bcaa7;border-radius:5px;
   background:var(--success);color:#174a2c;font-size:20px;font-weight:700;
 }
 .notification strong{text-transform:capitalize}
 .feed{margin-top:14px}
 .tweet{display:grid;grid-template-columns:74px 1fr;gap:12px;padding:16px;border-top:1px solid #d7d7d7;background:#fff}
 .tweet:first-child{border-top:0}
 .tweet .avatar{width:70px;height:70px}
 .tweet-head{display:flex;align-items:baseline;gap:6px}
 .tweet-name{font-size:24px}
 .tweet-handle,.time{font-size:20px;color:#555}
 .time{margin-left:auto}
 .tweet-text{font-size:24px;line-height:1.08;margin:2px 0 4px;overflow-wrap:anywhere}
 .tweet-text a{color:#075a78;text-decoration:none}
 .extend{font-size:18px;color:#444}
 .mood-chip{
   display:inline-flex;align-items:center;gap:6px;margin-top:8px;padding:5px 9px;border-radius:5px;
   color:#0d4f67;background:#eef9fd;border:1px solid #bee6f6;font-size:15px;font-weight:700;text-transform:capitalize;
 }
 @media(max-width:840px){
   .topbar{height:auto}.topbar-inner{min-height:78px;gap:24px}.brand{font-size:42px}.shell{grid-template-columns:1fr}
 }
 @media(max-width:540px){
   .topbar-inner,.shell{padding-left:14px;padding-right:14px}.brand{font-size:34px}.bird{width:42px;height:32px}
   .nav{font-size:20px}.composer h1{font-size:27px}textarea{font-size:19px}
   .composer-actions{gap:10px}.or{display:none}button{font-size:20px;min-width:98px}
   .tweet{grid-template-columns:54px 1fr}.tweet .avatar{width:52px;height:52px}.tweet-name{font-size:20px}
   .tweet-handle,.time{font-size:16px}.tweet-text{font-size:20px}.profile-head{grid-template-columns:66px 1fr}
 }
</style>
</head>
<body>
 <header class="topbar">
   <div class="topbar-inner">
     <div class="brand" aria-label="Twitter mood prediction">twitter<span class="bird" aria-hidden="true"></span></div>
     <div class="nav">Home</div>
   </div>
 </header>
 <main class="shell">
   <aside class="sidebar">
     <section class="panel profile">
       <div class="profile-head">
         <div class="avatar" aria-hidden="true"><div class="face"></div></div>
         <div><h2>@User123</h2><div class="handle">@User123</div></div>
       </div>
       <div class="stats">
         <div class="stat"><strong id="tweetCount">0</strong><span>Tweets</span></div>
         <div class="stat"><strong>169</strong><span>Followers</span></div>
         <div class="stat"><strong>523</strong><span>Following</span></div>
       </div>
       <div class="joined">Addronetal and in Twitter</div>
       <div class="trends">
         <h3>Trends:</h3>
         <a href="#">#MusicMonday</a>
         <a href="#">Justin Bieber</a>
       </div>
     </section>
   </aside>
   <section>
     <section class="panel composer" aria-labelledby="composerTitle">
       <h1 id="composerTitle">What's happening?</h1>
       <textarea id="txt" maxlength="280" placeholder="Write your tweet here..."></textarea>
       <div class="composer-actions">
         <span class="counter"><span id="remaining">280</span> characters left</span>
         <span class="or">Or</span>
         <button id="go" type="button" onclick="postTweet()">Tweet</button>
       </div>
       <div id="notification" class="notification" role="status" aria-live="polite"></div>
     </section>
     <section class="panel feed" id="feed" aria-label="Tweets">
       <article class="tweet">
         <div class="avatar" aria-hidden="true"><div class="face"></div></div>
         <div>
           <div class="tweet-head"><strong class="tweet-name">@User123</strong><span class="tweet-handle">@User123</span><span class="time">11h</span></div>
           <div class="tweet-text">Watching TV. So bored.</div>
           <div class="extend">Extend</div>
         </div>
       </article>
       <article class="tweet">
         <div class="avatar" aria-hidden="true"><div class="face"></div></div>
         <div>
           <div class="tweet-head"><strong class="tweet-name">John Smith</strong><span class="tweet-handle">@JohnSmith</span><span class="time">7h</span></div>
           <div class="tweet-text">Who’s going to the concert tonight? <a href="#">#music</a>.</div>
           <div class="extend">Extend</div>
         </div>
       </article>
       <article class="tweet">
         <div class="avatar" aria-hidden="true"><div class="face"></div></div>
         <div>
           <div class="tweet-head"><strong class="tweet-name">@User123</strong><span class="tweet-handle">@User123</span><span class="time">1h</span></div>
           <div class="tweet-text">Who’s going to the concert tonight? <a href="#">#music</a>.</div>
           <div class="extend">Extend</div>
         </div>
       </article>
     </section>
   </section>
 </main>
<script>
 var textarea=document.getElementById('txt');
 var remaining=document.getElementById('remaining');
 var tweetCount=document.getElementById('tweetCount');
 var feed=document.getElementById('feed');
 var notification=document.getElementById('notification');
 var count=0;

 function escapeHtml(value){
   return value.replace(/[&<>"']/g,function(ch){
     return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch];
   });
 }

 function linkTags(value){
   return escapeHtml(value).replace(/(^|\\s)(#[A-Za-z0-9_]+)/g,function(_,space,tag){
     return space+'<a href="#">'+tag+'</a>';
   });
 }

 function setBusy(isBusy){
   var button=document.getElementById('go');
   button.disabled=isBusy;
   button.textContent=isBusy?'Posting...':'Tweet';
 }

 function addTweet(text,mood,emoji,confidence){
   var article=document.createElement('article');
   article.className='tweet';
   article.innerHTML=
     '<div class="avatar" aria-hidden="true"><div class="face"></div></div>'+
     '<div>'+
       '<div class="tweet-head"><strong class="tweet-name">@User123</strong><span class="tweet-handle">@User123</span><span class="time">now</span></div>'+
       '<div class="tweet-text">'+linkTags(text)+'</div>'+
       '<div class="extend">Extend</div>'+
       '<div class="mood-chip">'+emoji+' mood: '+escapeHtml(mood)+' · '+confidence+'%</div>'+
     '</div>';
   feed.insertBefore(article,feed.firstChild);
   count+=1;
   tweetCount.textContent=String(count);
 }

 async function postTweet(){
   var text=textarea.value.trim();
   if(!text){textarea.focus();return;}
   setBusy(true);
   try{
     var response=await fetch('/predict',{
       method:'POST',
       headers:{'Content-Type':'application/json'},
       body:JSON.stringify({text:text})
     });
     if(!response.ok){throw new Error('Prediction failed');}
     var data=await response.json();
     var mood=data.primary.label;
     var emoji=data.primary.emoji || '';
     var confidence=Math.round(data.primary.conf*100);
     addTweet(text,mood,emoji,confidence);
     notification.innerHTML='You seem to be in <strong>'+escapeHtml(mood)+'</strong> '+emoji;
     notification.style.display='block';
     textarea.value='';
     remaining.textContent='280';
     textarea.focus();
   }catch(error){
     notification.textContent='Could not predict the mood. Please try again.';
     notification.style.display='block';
   }finally{
     setBusy(false);
   }
 }

 textarea.addEventListener('input',function(){
   remaining.textContent=String(280-textarea.value.length);
 });
 textarea.addEventListener('keydown',function(event){
   if((event.metaKey||event.ctrlKey)&&event.key==='Enter'){postTweet();}
 });
</script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html")
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if self.path != "/predict":
            self._send(404, json.dumps({"error": "not found"}))
            return
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or "{}")
        text = (payload.get("text") or "").strip()
        if not text:
            self._send(400, json.dumps({"error": "empty text"}))
            return
        self._send(200, json.dumps(predict(text)))

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    start_port = int(os.environ.get("PORT", "5000"))
    last_error = None
    for port in range(start_port, start_port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError as exc:
            last_error = exc
    else:
        raise last_error
    print(f"\nTwitter Mood Prediction running at  http://localhost:{port}\n(press Ctrl+C to stop)")
    server.serve_forever()
