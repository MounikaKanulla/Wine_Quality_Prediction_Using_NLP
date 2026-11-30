"""Shrink the app bundle safely.   Usage:  python slim_bundle.py <bundle_folder>
What it removes (none of it is used when predicting):
  * neural nets: Adam optimizer state and the duplicate 'best weights' copy saved by early stopping
  * TF-IDF vectorizers: the 'stop_words_' list of discarded n-grams
It checks that predictions on sample reviews barely change, and refuses to overwrite files if they do."""
import sys, os, shutil, joblib, numpy as np
from sklearn.neural_network import MLPRegressor

bundle = sys.argv[1]; md = os.path.join(bundle, "models")
mb = lambda p: os.path.getsize(p) / 1e6
SAMPLE = ["Bright aromas of green apple and lime lead to a crisp, zesty palate with a long mineral finish.",
          "Dark cherry, cedar and espresso with velvety tannins and a long spicy finish.",
          "Thin and watery with a sour edge and a short, disappointing finish.",
          "Ripe peach and honeysuckle with balanced acidity, an elegant and complex wine that will age beautifully."]
sys.path.insert(0, bundle)
from pipeline import WineRatingPredictor, MODEL_FEAT
files = sorted(f for f in os.listdir(md) if f.endswith(".joblib"))
models = [f[:-7] for f in files if f[:-7] in MODEL_FEAT]
before_size = sum(mb(os.path.join(md, f)) for f in files)

# reference predictions from the ORIGINAL files
ref = WineRatingPredictor(md, os.path.join(bundle, "ensembles.json")).predict_models(SAMPLE, models)

# write slimmed copies to a temp folder first
tmp = md + "_slim"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
for f in files:
    obj = joblib.load(os.path.join(md, f)); name = f[:-7]
    if name.startswith("vectorizer_"):
        if hasattr(obj, "stop_words_"): obj.stop_words_ = None
    else:
        est = getattr(obj, "regressor_", obj)
        if isinstance(est, MLPRegressor):
            for a in ("_optimizer", "_best_coefs", "_best_intercepts", "loss_curve_", "validation_scores_", "best_loss_"):
                if hasattr(est, a): setattr(est, a, None)
    joblib.dump(obj, os.path.join(tmp, f), compress=3)

# verify
shutil.copy(os.path.join(bundle, "ensembles.json"), os.path.join(bundle, "ensembles_tmp.json"))
new = WineRatingPredictor(tmp, os.path.join(bundle, "ensembles_tmp.json")).predict_models(SAMPLE, models)
os.remove(os.path.join(bundle, "ensembles_tmp.json"))
diff = float(np.abs(ref.values - new.values).max())
print(f"max prediction difference on sample reviews: {diff:.2e} points")
if diff > 1e-2:
    print("Difference too large - original files kept."); shutil.rmtree(tmp); sys.exit(1)
shutil.move(md, md + "_original_backup"); shutil.move(tmp, md)
after_size = sum(mb(os.path.join(md, f)) for f in os.listdir(md))
print(f"models folder: {before_size:.0f} MB -> {after_size:.0f} MB   (originals kept in models_original_backup; delete it when you are happy)")
for f in sorted(os.listdir(md)): print(f"  {f:28s} {mb(os.path.join(md, f)):7.1f} MB")