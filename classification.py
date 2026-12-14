import os
import logging
import math
from flask import Flask, render_template, request, url_for, send_file, redirect
from pyswip import Prolog
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_PATH = os.path.join(DATA_DIR, "pet_decision_tree_model.pkl")
TREE_IMG = os.path.join("static", "pet_decision_tree.png")
CSV_PATH = os.path.join(DATA_DIR, "pets_dataset.csv")
PROLOG_FILE = os.path.join(BASE_DIR, "pets.pl")

UPLOADED_APP_PATH = "/mnt/data/appp.txt"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs("static", exist_ok=True)

app = Flask(__name__, template_folder="templates")
logging.basicConfig(level=logging.INFO)
app.logger.setLevel(logging.DEBUG)

prolog = Prolog()
if os.path.exists(PROLOG_FILE):
    try:
        prolog.consult(PROLOG_FILE)
        app.logger.info("Consulted Prolog file: %s", PROLOG_FILE)
    except Exception:
        app.logger.exception("Failed to consult Prolog file: %s", PROLOG_FILE)
else:
    app.logger.warning("Prolog file %s not found. Prolog queries will fail until you provide it.", PROLOG_FILE)

def sanitize_atom(name: str) -> str:
    if name is None:
        return "''"
    s = str(name).strip()
    if s == "":
        return "''"
    if s.replace('.', '', 1).lstrip('-').isdigit():
        return s
    token = s.lower().replace(" ", "_")
    if token.isidentifier() and token[0].isalpha():
        return token
    return "'" + s.replace("'", "\\'") + "'"

def export_prolog_classification(csv_path=CSV_PATH):
    """Export pet facts to CSV for training."""
    rows = []
    try:
        q = list(prolog.query("pet(Pet, _, KidsOk, Cost, Type, AllergyOk, Need)."))
        for r in q:
            try:
                rows.append({
                    "pet": str(r.get("Pet")),
                    "kids_ok": str(r.get("KidsOk")),
                    "cost": int(r.get("Cost")),
                    "type": str(r.get("Type")),
                    "allergy_ok": str(r.get("AllergyOk")),
                    "housing_need": str(r.get("Need"))
                })
            except Exception:
                continue
    except Exception:
        app.logger.exception("Error querying Prolog to export classification CSV")

    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_csv(csv_path, index=False)
        app.logger.info("Exported classification CSV to %s (rows=%d)", csv_path, len(df))
    else:
        app.logger.warning("No rows exported from Prolog; CSV empty.")
    return df

def load_dataset(csv_path=CSV_PATH):
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            app.logger.info("Loaded dataset %s (rows=%d)", csv_path, len(df))
            return df
        except Exception:
            app.logger.exception("Failed to read CSV; will try to export from Prolog.")
    return export_prolog_classification(csv_path)

def train_decision_tree(save_path=MODEL_PATH, max_depth=5, test_size=0.2, random_state=42):
    df = load_dataset()
    if df is None or df.empty:
        app.logger.error("No dataset available to train model.")
        return None

    encoders = {}
    for col in ['kids_ok', 'type', 'allergy_ok', 'housing_need']:
        le = LabelEncoder()
        df[col] = df[col].astype(str).str.strip().fillna("unknown")
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    X = df[['kids_ok', 'cost', 'type', 'allergy_ok', 'housing_need']].copy()
    y = df['pet'].astype(str).copy()
    target_le = LabelEncoder()
    y_enc = target_le.fit_transform(y)
    encoders['pet'] = target_le

    # train/test split
    stratify_arg = y_enc if len(np.unique(y_enc)) > 1 else None
    if len(X) < 5:
        test_size = 0.4
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=test_size, random_state=random_state, stratify=stratify_arg
    )
    clf = DecisionTreeClassifier(criterion="entropy", max_depth=max_depth, random_state=random_state)
    clf.fit(X_train, y_train)

    y_pred_test = clf.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred_test) * 100.0
    y_pred_train = clf.predict(X_train)
    train_acc = accuracy_score(y_train, y_pred_train) * 100.0

    n_nodes = getattr(clf.tree_, "node_count", None)
    n_leaves = getattr(clf.tree_, "n_leaves", None)
    actual_depth = getattr(clf.tree_, "max_depth", None)
    n_features = X.shape[1]
    n_samples = len(X)

    vc_dimension = n_features * (2 ** (min(actual_depth if actual_depth is not None else 1, 6)))

    model_data = {
        "clf": clf,
        "encoders": encoders,
        "test_accuracy": round(test_acc, 2),
        "train_accuracy": round(train_acc, 2),
        "feature_names": list(X.columns),
        "max_depth": max_depth,
        "actual_depth": actual_depth,
        "n_nodes": n_nodes,
        "n_leaves": n_leaves,
        "n_features": n_features,
        "n_samples": n_samples,
        "vc_dimension": vc_dimension,
        "epsilon": 0.1,
        "delta": 0.05,
        "pac_sample_complexity": int(math.ceil((1/0.1) * (vc_dimension * math.log(1/0.1 + 1e-9) + math.log(1/0.05 + 1e-9)))) if vc_dimension>0 else 0,
    }
    joblib.dump(model_data, save_path)
    app.logger.info("Saved trained model to %s", save_path)

    try:
        plt.figure(figsize=(12,8))
        plot_tree(clf, feature_names=X.columns, class_names=target_le.classes_, filled=True, rounded=True, fontsize=10)
        plt.tight_layout()
        plt.savefig(TREE_IMG, dpi=150, bbox_inches="tight")
        plt.close()
        app.logger.info("Saved tree image to %s", TREE_IMG)
    except Exception:
        app.logger.exception("Could not create tree visualization")

    return model_data

def load_model(save_path=MODEL_PATH):
    if not os.path.exists(save_path):
        return None
    try:
        return joblib.load(save_path)
    except Exception:
        app.logger.exception("Failed to load model")
        return None

@app.route("/")
def root():
    return redirect(url_for("compare_form"))

@app.route("/compare_form", methods=["GET"])
def compare_form():
    return render_template("compare_form.html", uploaded_app_path=UPLOADED_APP_PATH)

@app.route("/compare_prediction", methods=["POST"])
def compare_prediction():
    kids_ok = request.form.get("kids_ok", "yes").strip()
    cost_raw = request.form.get("cost", "3000")
    try:
        cost = int(cost_raw)
    except Exception:
        cost = 3000
    pet_type = request.form.get("type", "mammal").strip()
    allergy_ok = request.form.get("allergy_ok", "no").strip()
    housing_need = request.form.get("housing_need", "none").strip()
    prolog_result = "N/A"
    try:
        try_queries = [
            f"predict_pet({cost}, {sanitize_atom(kids_ok)}, {sanitize_atom(allergy_ok)}, Pet).",
            f"predict_pet({cost}, {sanitize_atom(kids_ok)}, {sanitize_atom(allergy_ok)}, {sanitize_atom(pet_type)}, {sanitize_atom(housing_need)}, Pet)."
        ]
        prolog_res = None
        for q in try_queries:
            try:
                rr = list(prolog.query(q, maxresult=1))
                if rr:
                    prolog_res = rr[0]
                    break
            except Exception:
                continue
        if prolog_res:
            prolog_pet = prolog_res.get("Pet") or prolog_res.get("P")
            prolog_result = str(prolog_pet)
        else:
            fallback_query = f"pet(Pet, _, {sanitize_atom(kids_ok)}, C, {sanitize_atom(pet_type)}, {sanitize_atom(allergy_ok)}, {sanitize_atom(housing_need)})."
            rr2 = list(prolog.query(fallback_query, maxresult=1))
            if rr2:
                prolog_result = str(rr2[0]['Pet'])
    except Exception:
        app.logger.exception("Prolog query failed")
        prolog_result = "N/A"
    model_data = load_model()
    if model_data is None:
        model_data = train_decision_tree(max_depth=5)

    ml_result = "N/A"
    try:
        clf = model_data["clf"]
        encoders = model_data["encoders"]

        def enc(col, val):
            le = encoders.get(col)
            if le is None:
                return 0
            val = str(val).strip()
            classes = list(le.classes_)
            if val in classes:
                return int(le.transform([val])[0])
            try:
                return int(le.transform([classes[0]])[0])
            except Exception:
                return 0

        feat_order = model_data.get("feature_names", ['kids_ok', 'cost', 'type', 'allergy_ok', 'housing_need'])
        input_vals = {
            'kids_ok': enc('kids_ok', kids_ok),
            'cost': float(cost),
            'type': enc('type', pet_type),
            'allergy_ok': enc('allergy_ok', allergy_ok),
            'housing_need': enc('housing_need', housing_need)
        }
        X_in = pd.DataFrame([[ input_vals[c] for c in feat_order ]], columns=feat_order)
        pred_enc = clf.predict(X_in)[0]
        pet_name = encoders['pet'].inverse_transform([pred_enc])[0] if 'pet' in encoders else str(pred_enc)
        ml_result = pet_name
    except Exception:
        app.logger.exception("ML prediction failed")
        ml_result = "N/A"

    matched = str(prolog_result).lower().strip() == str(ml_result).lower().strip()
    safe_model_data = {
        'test_accuracy': model_data.get('test_accuracy', "N/A"),
        'train_accuracy': model_data.get('train_accuracy', "N/A"),
        'max_depth': model_data.get('max_depth', "N/A"),
        'n_nodes': model_data.get('n_nodes', "N/A"),
        'n_leaves': model_data.get('n_leaves', "N/A"),
        'n_samples': model_data.get('n_samples', "N/A"),
        'n_features': model_data.get('n_features', "N/A"),
        'actual_depth': model_data.get('actual_depth', "N/A"),
        'vc_dimension': model_data.get('vc_dimension', "N/A"),
        'pac_sample_complexity': model_data.get('pac_sample_complexity', "N/A"),
        'epsilon': model_data.get('epsilon', 0.1),
        'delta': model_data.get('delta', 0.05),
        'pac_sufficient': (model_data.get('n_samples', 0) >= model_data.get('pac_sample_complexity', float('inf')))
    }

    decision_tree_url = url_for('decision_tree_image') if os.path.exists(TREE_IMG) else None

    return render_template(
        "compare_result.html",
        kids_ok=kids_ok,
        cost=cost,
        pet_type=pet_type,
        allergy_ok=allergy_ok,
        housing_need=housing_need,
        prolog_result=prolog_result,
        ml_result=ml_result,
        matched=matched,
        model_data=safe_model_data,
        decision_tree_url=decision_tree_url,
        uploaded_app_url=UPLOADED_APP_PATH
    )

@app.route("/decision_tree_image")
def decision_tree_image():
    if not os.path.exists(TREE_IMG):
        return "Decision tree image not found. Train the model first.", 404
    return send_file(TREE_IMG, mimetype="image/png")

@app.route("/uploaded_app")
def uploaded_app():
    if os.path.exists(UPLOADED_APP_PATH):
        return send_file(UPLOADED_APP_PATH, mimetype="text/plain", attachment_filename=os.path.basename(UPLOADED_APP_PATH))
    return "Uploaded file not found on disk.", 404
if __name__ == "__main__":
    if not os.path.exists(CSV_PATH):
        app.logger.info("CSV dataset not found; attempting to export from Prolog.")
        export_prolog_classification(CSV_PATH)
    app.run(debug=True, port=5000)
