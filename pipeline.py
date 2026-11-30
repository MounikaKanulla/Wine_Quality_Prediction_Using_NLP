
import os, re, json, joblib, numpy as np, pandas as pd, scipy.sparse as sp

SCORE_PAT = re.compile(r"\b(?:scor\w*|rated?|rating|points?|pts)\b[^.]{0,15}?\b(?:8\d|9\d|100)\b|\b(?:8\d|9\d|100)\s*(?:points?|pts)\b", re.I)
FEAT_NEEDS = {"word": ["word"], "char": ["char"], "wc": ["word", "char"], "svd": ["word", "svd"]}
MODEL_FEAT = {"ridge_word_a05": "word", "ridge_word_a2": "word", "ridge_char": "char", "ridge_wc": "wc", "linsvr_word": "word",
              "sgd_enet_word": "word", "hgb_svd": "svd", "dl_mlp_word": "word", "dl_mlp_word_wide": "word", "dl_mlp_char": "char", "dl_mlp_svd": "svd"}

def clean_text(s):
    return re.sub(r"\s+", " ", SCORE_PAT.sub(" ", str(s))).strip()

class WineRatingPredictor:
    # Loads saved vectorizers/models/ensemble weights. Never retrains.
    def __init__(self, model_dir, ensembles_json):
        self.dir = model_dir; self.ens = json.load(open(ensembles_json)); self._m = {}; self._v = {}
    def _vec(self, k):
        if k not in self._v: self._v[k] = joblib.load(os.path.join(self.dir, f"vectorizer_{k}.joblib"))
        return self._v[k]
    def _model(self, n):
        if n not in self._m: self._m[n] = joblib.load(os.path.join(self.dir, f"{n}.joblib"))
        return self._m[n]
    def _features(self, texts, kinds):
        need = set(c for k in kinds for c in FEAT_NEEDS[k]); F = {}
        if "word" in need: F["word"] = self._vec("word").transform(texts)
        if "char" in need: F["char"] = self._vec("char").transform(texts)
        if "svd" in need: F["svd"] = self._vec("svd").transform(F["word"]).astype(np.float32)
        if "wc" in kinds: F["wc"] = sp.hstack([F["word"], F["char"]]).tocsr()
        return F
    def predict_models(self, texts, models):
        texts = [clean_text(t) for t in texts]; F = self._features(texts, {MODEL_FEAT[m] for m in models})
        return pd.DataFrame({m: self._model(m).predict(F[MODEL_FEAT[m]]) for m in models})
    def predict_ensembles(self, texts, ens_names):
        used = sorted({m for e in ens_names for m in self.ens[e]["models"]}); P = self.predict_models(texts, used)
        out = pd.DataFrame({e: P[self.ens[e]["models"]].values @ np.array(self.ens[e]["weights"]) + self.ens[e]["intercept"] for e in ens_names})
        return out, P
