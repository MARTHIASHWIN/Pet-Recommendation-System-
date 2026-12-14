import os
import re
import uuid
import logging
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, url_for, send_file
from pyswip import Prolog
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, KFold, cross_val_predict
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
import random
import joblib
import io
import base64
import math
from scipy.special import comb
import graphviz
import sys
import time

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
app.logger.setLevel(logging.DEBUG)
if not os.path.exists('static'):
    os.makedirs('static')

prolog = Prolog()
PROLOG_FILES = ["pets.pl"]

for f in PROLOG_FILES:
    try:
        prolog.consult(f)
        app.logger.info("Consulted Prolog file: %s", f)
    except Exception as e:
        app.logger.error("Failed to consult %s: %s", f, e)

os.makedirs("static", exist_ok=True)
os.makedirs("data", exist_ok=True)


def consult_kb(prolog):
    prolog.consult("pets_search.pl")

def sanitize_atom(name: str) -> str:
    if name is None:
        return "''"
    s = str(name).strip()
    if re.fullmatch(r'-?\d+', s):
        return s
    token = s.lower().replace(" ", "_")
    if re.match(r'^[a-z_][a-z0-9_]*$', token):
        return token
    return "'" + s.replace("'", "\\'") + "'"

def prolog_list_to_py(obj):
    if obj is None:
        return []
    if isinstance(obj, list):
        return [str(x) for x in obj]
    s = str(obj).strip()
    if s.startswith("[") and s.endswith("]"):
        return [p.strip() for p in s[1:-1].split(",") if p.strip()]
    return [s]

def prolog_list_to_py(pl_list):
    if isinstance(pl_list, list):
        return [str(item) for item in pl_list]
    return [str(pl_list)]

def generate_pie_chart(pet_name: str, care_time: int, free_time: int) -> str:
    safe = re.sub(r'[^a-z0-9_]', '_', str(pet_name).lower())
    fname = f"static/{uuid.uuid4().hex}_{safe}.png"
    plt.figure(figsize=(4,4))
    sizes = [max(0, care_time), max(0, free_time)]
    labels = ["Care Time", "Free Time"]
    if sum(sizes) == 0:
        sizes = [1,0]
    plt.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=90)
    plt.title(f"{str(pet_name).replace('_',' ').capitalize()} • Daily Time")
    plt.savefig(fname, bbox_inches="tight")
    plt.close()
    return fname

def safe_float(x):
    """Convert x to float if possible, otherwise return None."""
    try:
        if x is None:
            return None
        if hasattr(x, "item"):
            x = x.item()
        return float(x)
    except Exception:
        return None

def pct_diff(a, b):
    """Absolute percent difference |a-b|/|b|*100, or None when not computable."""
    a_f = safe_float(a)
    b_f = safe_float(b)
    if a_f is None or b_f is None or b_f == 0:
        return None
    try:
        return abs(a_f - b_f) / abs(b_f) * 100.0
    except Exception:
        return None


def export_prolog_classification():
    """Export pet data for classification"""
    rows = []
    try:
        q = list(prolog.query("pet(Pet, _, KidsOk, Cost, Type, AllergyOk, Need)."))
        for r in q:
            rows.append({
                "pet": str(r["Pet"]),
                "kids_ok": str(r["KidsOk"]),
                "cost": int(r["Cost"]),
                "type": str(r["Type"]),
                "allergy_ok": str(r["AllergyOk"]),
                "housing_need": str(r["Need"])
            })
    except Exception as e:
        app.logger.debug("export_prolog_classification error: %s", e)
    df = pd.DataFrame(rows)
    df.to_csv("data/pets_dataset.csv", index=False)
    return df

def export_regression_data():
    """Export pet data for regression (predicting care time)"""
    rows = []
    try:
        q = list(prolog.query("pet(Pet, _, KidsOk, Cost, Type, AllergyOk, Need), care_time(Pet, Minutes)."))
        for r in q:
            rows.append({
                "pet": str(r.get("Pet")),
                "cost": int(r.get("Cost")),
                "kids_ok": str(r.get("KidsOk")),
                "type": str(r.get("Type")),
                "allergy_ok": str(r.get("AllergyOk")),
                "housing_need": str(r.get("Need")),
                "care_time": float(r.get("Minutes"))
            })
    except Exception as e:
        app.logger.debug("export_regression_data error: %s", e)
    df = pd.DataFrame(rows)
    df.to_csv("data/pets_regression.csv", index=False)
    return df

def train_decision_tree_full(max_depth=5, test_size=0.2, random_state=42, save_path="data/pet_decision_tree_model.pkl"):
    """Train decision tree classifier for pet recommendation - FIXED VERSION"""
    df = export_prolog_classification()
    
    if df.empty:
        return None

    encoders = {}
    for col in ['kids_ok', 'type', 'allergy_ok', 'housing_need']:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
    
    X = df[['kids_ok', 'cost', 'type', 'allergy_ok', 'housing_need']].copy()
    y = df['pet'].copy()
    
    target_le = LabelEncoder()
    y_encoded = target_le.fit_transform(y)
    encoders['pet'] = target_le
    
    class_counts = pd.Series(y_encoded).value_counts()
    min_class_count = class_counts.min()
    
    if min_class_count < 2 or len(df) < 10:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=random_state
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
        )
    
    clf = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=max_depth,
        random_state=random_state
    )
    clf.fit(X_train, y_train)

    y_pred_test = clf.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred_test) * 100
    
    y_pred_train = clf.predict(X_train)
    train_accuracy = accuracy_score(y_train, y_pred_train) * 100

    model_data = {
        "clf": clf,
        "encoders": encoders,
        "test_accuracy": round(test_accuracy, 2),
        "train_accuracy": round(train_accuracy, 2),
        "test_size": test_size,
        "random_state": random_state,
        "max_depth": max_depth,
        "feature_names": list(X.columns),
        "n_samples": len(X)
    }
    joblib.dump(model_data, save_path)
    
    try:
        plt.figure(figsize=(20, 10))
        plot_tree(clf, feature_names=X.columns, class_names=target_le.classes_, 
                  filled=True, rounded=True, fontsize=10)
        plt.savefig("static/pet_decision_tree.png", bbox_inches="tight", dpi=150)
        plt.close()
    except Exception as e:
        print(f"Warning: Could not generate tree visualization: {e}")
    
    print(f"✅ Decision Tree trained - Test Accuracy: {test_accuracy:.2f}%")
    
    return model_data

    plt.figure(figsize=(20, 10))
    plot_tree(clf, feature_names=X.columns, class_names=target_le.classes_, 
              filled=True, rounded=True, fontsize=10)
    plt.savefig("static/pet_decision_tree.png", bbox_inches="tight", dpi=150)
    plt.close()
    
    print(f"✅ Decision Tree trained - Test Accuracy: {test_accuracy:.2f}%")
    
    return model_data

def load_model(save_path="data/pet_decclaision_tree_model.pkl"):
    """Load trained model"""
    if not os.path.exists(save_path):
        return None
    return joblib.load(save_path)

def calculate_vc_dimension(max_depth, n_features):
    vc_dim = n_features * max_depth  # ✅ NEW
    return vc_dim

def calculate_pac_sample_complexity(vc_dim, epsilon=0.1, delta=0.05):
    if epsilon <= 0 or delta <= 0:
        return None

    base_samples = 10 * vc_dim
    epsilon_factor = 0.1 / epsilon
    confidence_factor = 1 + math.log(1/delta)
    
    sample_complexity = base_samples * epsilon_factor * confidence_factor
    return math.ceil(sample_complexity)

def calculate_generalization_bound(vc_dim, n_samples, delta=0.05):
    """Calculate generalization error bound"""
    if n_samples <= vc_dim:
        return "N/A"
    
    try:
        numerator = vc_dim * math.log(2 * n_samples / vc_dim) + math.log(4 / delta)
        bound = math.sqrt(numerator / (2 * n_samples))
        return round(bound * 100, 2)
    except:
        return "N/A"

def calculate_shatter_coefficient(vc_dim, n_samples):
    """Calculate growth function (shatter coefficient)"""
    try:
        if n_samples <= vc_dim:
            return 2 ** n_samples
        
        shatter = sum(comb(n_samples, i, exact=True) for i in range(min(vc_dim + 1, n_samples + 1)))
        return shatter
    except:
        return "N/A"

def train_decision_tree_full(max_depth=5, test_size=0.2, random_state=42, save_path="data/pet_decision_tree_model.pkl"):
    """Train decision tree classifier with VC dimension and PAC learning metrics"""
    df = export_prolog_classification()
    
    if df.empty:
        return None

    encoders = {}
    for col in ['kids_ok', 'type', 'allergy_ok', 'housing_need']:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
    
    X = df[['kids_ok', 'cost', 'type', 'allergy_ok', 'housing_need']].copy()
    y = df['pet'].copy()

    target_le = LabelEncoder()
    y_encoded = target_le.fit_transform(y)
    encoders['pet'] = target_le
    
    n_features = X.shape[1]
    n_samples = len(X)

    epsilon = 0.1  
    delta = 0.05

    vc_dim = calculate_vc_dimension(max_depth, n_features)

    pac_complexity = calculate_pac_sample_complexity(vc_dim, epsilon=epsilon, delta=delta)
    generalization_bound = calculate_generalization_bound(vc_dim, n_samples, delta=delta)
    shatter_coef = calculate_shatter_coefficient(vc_dim, n_samples)
    
    pac_sufficient = n_samples >= pac_complexity if pac_complexity else False

    class_counts = pd.Series(y_encoded).value_counts()
    min_class_count = class_counts.min()

    if min_class_count < 2 or len(df) < 10:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=random_state
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
        )

    clf = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=max_depth,
        random_state=random_state
    )
    clf.fit(X_train, y_train)

    y_pred_test = clf.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred_test) * 100
    
    y_pred_train = clf.predict(X_train)
    train_accuracy = accuracy_score(y_train, y_pred_train) * 100

    n_nodes = clf.tree_.node_count
    n_leaves = clf.tree_.n_leaves
    actual_depth = clf.tree_.max_depth
    
    model_data = {
        "clf": clf,
        "encoders": encoders,
        "test_accuracy": round(test_accuracy, 2),
        "train_accuracy": round(train_accuracy, 2),
        "test_size": test_size,
        "random_state": random_state,
        "max_depth": max_depth,
        "actual_depth": actual_depth,
        "feature_names": list(X.columns),
        "n_samples": n_samples,
        "n_features": n_features,
        "n_nodes": n_nodes,
        "n_leaves": n_leaves,
        "vc_dimension": vc_dim,
        "pac_sample_complexity": pac_complexity if pac_complexity else 0,
        "pac_sufficient": pac_sufficient,
        "generalization_bound": generalization_bound,
        "shatter_coefficient": shatter_coef,
        "epsilon": epsilon,  
        "delta": delta      
    }
    joblib.dump(model_data, save_path)
    
    try:
        plt.figure(figsize=(20, 10))
        plot_tree(clf, feature_names=X.columns, class_names=target_le.classes_, 
                  filled=True, rounded=True, fontsize=10)
        plt.savefig("static/pet_decision_tree.png", bbox_inches="tight", dpi=150)
        plt.close()
    except Exception as e:
        print(f"Warning: Could not generate tree visualization: {e}")
    
    print(f"✅ Decision Tree trained - Test Accuracy: {test_accuracy:.2f}%")
    print(f"📊 VC Dimension: {vc_dim}")
    print(f"📊 PAC Sample Complexity: {pac_complexity}")
    print(f"📊 PAC Sufficient Samples: {pac_sufficient}")
    
    return model_data

@app.route("/compare_form", methods=['GET'])
def compare_form():
    """Show form to compare Prolog and ML predictions"""
    return render_template("compare_form.html")
@app.route("/compare_prediction", methods=["POST"])
def compare_prediction():
    kids_ok_raw = request.form.get("kids_ok", "yes").strip()
    cost = int(request.form.get("cost", "3000"))
    pet_type_raw = request.form.get("type", "mammal").strip()
    allergy_ok_raw = request.form.get("allergy_ok", "no").strip()
    housing_need_raw = request.form.get("housing_need", "none").strip()

    kids_atom = sanitize_atom(kids_ok_raw)
    allergy_atom = sanitize_atom(allergy_ok_raw)
    type_atom = sanitize_atom(pet_type_raw)
    need_atom = sanitize_atom(housing_need_raw)

    prolog_pet = "No match found"
    try:
        prolog_query = f"predict_pet({cost}, {kids_atom}, {allergy_atom}, Pet)."
        q = list(prolog.query(prolog_query))
        if q:
            prolog_pet = str(q[0]["Pet"])
    except Exception as e:
        app.logger.exception("Prolog predict_pet error")
        prolog_pet = f"Error: {e}"

    model_data = load_model()
    if model_data is None:
        model_data = train_decision_tree_full(max_depth=5)
        if model_data is None:
            model_data = {
                "clf": None,
                "encoders": {},
                "test_accuracy": "N/A",
                "train_accuracy": "N/A",
                "vc_dimension": None,
                "pac_sample_complexity": None
            }

    clf = model_data.get("clf")
    encoders = model_data.get("encoders", {})

    ml_pet = "ML error"
    try:
        feat_order = ['kids_ok', 'cost', 'type', 'allergy_ok', 'housing_need']
        input_vals = {}
        for col, raw in zip(['kids_ok', 'type', 'allergy_ok', 'housing_need'],
                            [kids_ok_raw, pet_type_raw, allergy_ok_raw, housing_need_raw]):
            le = encoders.get(col)
            raw_str = str(raw).strip()
            if le is None:
                input_vals[col] = 0
            else:
                if raw_str in list(le.classes_):
                    input_vals[col] = int(le.transform([raw_str])[0])
                else:
                    input_vals[col] = 0
        input_vals['cost'] = float(cost)
        X_test = pd.DataFrame([[ input_vals[c] for c in feat_order ]], columns=feat_order)
        if clf is not None:
            ml_pred_enc = clf.predict(X_test)[0]
            target_le = encoders.get('pet')
            ml_pet = target_le.inverse_transform([ml_pred_enc])[0] if target_le is not None else str(ml_pred_enc)
        else:
            ml_pet = "No ML model"
    except Exception as e:
        app.logger.exception("ML prediction error")
        ml_pet = f"Error: {e}"

    matched = str(prolog_pet).lower().strip() == str(ml_pet).lower().strip()

    vc_dim = model_data.get("vc_dimension", None)
    pac_sample = model_data.get("pac_sample_complexity", None)
    test_acc = model_data.get("test_accuracy", None)

    return render_template("compare_result.html",
                           kids_ok=kids_ok_raw,
                           cost=cost,
                           pet_type=pet_type_raw,
                           allergy_ok=allergy_ok_raw,
                           housing_need=housing_need_raw,
                           prolog_result=prolog_pet,
                           ml_result=ml_pet,
                           matched=matched,
                           vc_dim=vc_dim,
                           pac_sample=pac_sample,
                           model_data=model_data,
                           decision_tree_url=url_for("decision_tree_image"))

@app.route("/ml_predict", methods=["POST"])
def ml_predict():
    """Get ML prediction for pet recommendation"""
    kids_ok = request.form.get("kids_ok")
    cost = int(request.form.get("cost"))
    pet_type = request.form.get("type")
    allergy_ok = request.form.get("allergy_ok")
    housing_need = request.form.get("housing_need")
    
    model_data = load_model()
    
    required_attrs = ['epsilon', 'delta', 'vc_dimension', 'pac_sample_complexity']
    needs_retrain = False
    
    if model_data is None:
        needs_retrain = True
    else:
        for attr in required_attrs:
            if attr not in model_data:
                needs_retrain = True
                break
    
    if needs_retrain:
        model_data = train_decision_tree_full(max_depth=5)
    
    clf = model_data['clf']
    encoders = model_data['encoders']

    enc_input = {}
    try:
        for col, value in zip(['kids_ok', 'type', 'allergy_ok', 'housing_need'], 
                              [kids_ok, pet_type, allergy_ok, housing_need]):
            le = encoders[col]
            enc_input[col] = int(le.transform([value])[0]) if value in le.classes_ else 0
        enc_input['cost'] = cost
        
        input_df = pd.DataFrame([enc_input])
        input_df = input_df[['kids_ok', 'cost', 'type', 'allergy_ok', 'housing_need']]
        
        ml_pred = clf.predict(input_df)[0]
        ml_result = encoders['pet'].inverse_transform([ml_pred])[0]
    except Exception as e:
        ml_result = f"Error: {str(e)}"
    
    return render_template(
        "ml_result.html",
        model_data=model_data,
        ml_result=ml_result,
        kids_ok=kids_ok,
        cost=cost,
        pet_type=pet_type,
        allergy_ok=allergy_ok,
        housing_need=housing_need,
        decision_tree_url=url_for("decision_tree_image")
    )

def force_retrain_model():
    """Force retrain the model with all required attributes"""
    import os
    
    model_path = "data/pet_decision_tree_model.pkl"
    if os.path.exists(model_path):
        os.remove(model_path)
        print(f"✅ Deleted old model: {model_path}")

    print("🔄 Training new model with all required attributes...")
    model_data = train_decision_tree_full(max_depth=5)

    required_attrs = ['epsilon', 'delta', 'vc_dimension', 'pac_sample_complexity', 
                     'test_accuracy', 'train_accuracy', 'n_features', 'n_samples']
    
    print("\n📋 Verification:")
    for attr in required_attrs:
        has_attr = attr in model_data
        status = "✅" if has_attr else "❌"
        value = model_data.get(attr, "MISSING")
        print(f"{status} {attr}: {value}")
    
    return model_data

@app.route("/decision_tree_image")
def decision_tree_image():
    """Serve decision tree image"""
    if not os.path.exists("static/pet_decision_tree.png"):
        return "Decision tree image not found. Train the model first.", 404
    return send_file("static/pet_decision_tree.png", mimetype="image/png")

@app.route("/regression_form", methods=["GET"])
def regression_form():
    """Show regression form"""
    return render_template("regression_form.html")

@app.route("/regression_predict", methods=["POST"])
def regression_predict():
    kids_ok = request.form.get("kids_ok", "yes").strip()
    cost_raw = request.form.get("cost", "3000")
    try:
        cost = int(cost_raw)
    except Exception:
        cost = 3000
    pet_type = request.form.get("type", "mammal").strip()
    allergy_ok = request.form.get("allergy_ok", "no").strip()
    housing_need = request.form.get("housing_need", "none").strip()

    try:
        predicted_time, mae, rmse = run_regression(kids_ok, cost, pet_type, allergy_ok, housing_need)
    except Exception as e:
        app.logger.exception("ML regression error")
        predicted_time, mae, rmse = None, None, None

    try:
        prolog_time = run_prolog_regression(kids_ok, cost, pet_type, allergy_ok, housing_need)
    except Exception as e:
        app.logger.exception("Prolog regression error")
        prolog_time = None

    predicted_time_num = safe_float(predicted_time)
    prolog_time_num = safe_float(prolog_time)
    mae_num = safe_float(mae)
    rmse_num = safe_float(rmse)

    diff = None
    percent_difference = None
    if predicted_time_num is not None and prolog_time_num is not None:
        try:
            diff = abs(predicted_time_num - prolog_time_num)
            if prolog_time_num != 0:
                percent_difference = (diff / abs(prolog_time_num)) * 100.0
        except Exception:
            diff = None
            percent_difference = None

    single_mae = mae_num if mae_num is not None else "N/A"
    single_rmse = rmse_num if rmse_num is not None else "N/A"

    return render_template(
        "regression_result.html",
        kids_ok=kids_ok,
        cost=cost,
        pet_type=pet_type,
        allergy_ok=allergy_ok,
        housing_need=housing_need,
        predicted_time=(predicted_time_num if predicted_time_num is not None else "N/A"),
        prolog_time=(prolog_time_num if prolog_time_num is not None else "N/A"),
        mae=(mae_num if mae_num is not None else "N/A"),
        rmse=(rmse_num if rmse_num is not None else "N/A"),
        single_mae=single_mae,
        single_rmse=single_rmse,
        percent_diff=(percent_difference if percent_difference is not None else None),
        diff=(diff if diff is not None else None)
    )

def run_regression(kids_ok, cost, pet_type, allergy_ok, housing_need):
    """
    FIXED regression that calculates proper MAE/RMSE for the specific input
    """
    df = export_regression_data()
    
    if df.empty or 'care_time' not in df.columns:
        return 0, 0, 0

    df['kids_ok'] = df['kids_ok'].astype(str).str.strip()
    df['type'] = df['type'].astype(str).str.strip()
    df['allergy_ok'] = df['allergy_ok'].astype(str).str.strip()
    df['housing_need'] = df['housing_need'].astype(str).str.strip()
    df['cost'] = df['cost'].astype(float)
    df['care_time'] = df['care_time'].astype(float)
    
    encoders = {}
    df_encoded = df.copy()
    
    for col in ['kids_ok', 'type', 'allergy_ok', 'housing_need']:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col])
        encoders[col] = le
    
    X = df_encoded[['kids_ok', 'cost', 'type', 'allergy_ok', 'housing_need']].values
    y = df_encoded['care_time'].values
    
    model = LinearRegression()
    model.fit(X, y)

    input_values = []
    for col, value in zip(['kids_ok', 'type', 'allergy_ok', 'housing_need'], 
                          [kids_ok, pet_type, allergy_ok, housing_need]):
        le = encoders[col]
        value_str = str(value).strip()
        if value_str in le.classes_:
            encoded_val = le.transform([value_str])[0]
        else:
            encoded_val = 0
        input_values.append(encoded_val)

    input_values.insert(1, float(cost))  
    
    input_X = np.array(input_values).reshape(1, -1)

    predicted_time = model.predict(input_X)[0]

    similar_mask = (
        (df['kids_ok'] == str(kids_ok).strip()) & 
        (df['type'] == str(pet_type).strip()) & 
        (df['allergy_ok'] == str(allergy_ok).strip()) & 
        (df['housing_need'] == str(housing_need).strip())
    )
    
    similar_instances = df[similar_mask]
    
    if len(similar_instances) > 0:
        actual_times = similar_instances['care_time'].values
        errors = np.abs(actual_times - predicted_time)
        mae = np.mean(errors)
        rmse = np.sqrt(np.mean((actual_times - predicted_time) ** 2))
        
        print(f"Found {len(similar_instances)} similar instances")
        print(f"Actual times: {actual_times}")
        print(f"Predicted: {predicted_time}")
        print(f"MAE: {mae}, RMSE: {rmse}")
    else:
        from sklearn.model_selection import LeaveOneOut, cross_val_predict
        
        if len(X) < 10:
            loo = LeaveOneOut()
            y_pred_cv = []
            for train_idx, test_idx in loo.split(X):
                X_train_cv, X_test_cv = X[train_idx], X[test_idx]
                y_train_cv, y_test_cv = y[train_idx], y[test_idx]
                
                model_cv = LinearRegression()
                model_cv.fit(X_train_cv, y_train_cv)
                y_pred_cv.append(model_cv.predict(X_test_cv)[0])
            
            y_pred_cv = np.array(y_pred_cv)
            mae = mean_absolute_error(y, y_pred_cv)
            rmse = np.sqrt(mean_squared_error(y, y_pred_cv))
        else:
            n_splits = min(5, len(X))
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
            y_pred_cv = cross_val_predict(model, X, y, cv=cv)
            mae = mean_absolute_error(y, y_pred_cv)
            rmse = np.sqrt(mean_squared_error(y, y_pred_cv))
        
        print(f"No similar instances found, using CV estimates")
        print(f"MAE: {mae}, RMSE: {rmse}")
    
    return round(predicted_time, 2), round(mae, 2), round(rmse, 2)

def run_prolog_regression(kids_ok_raw, cost, pet_type_raw, allergy_ok_raw, housing_need_raw):

    try:
        kids_atom = sanitize_atom(kids_ok_raw)
        allergy_atom = sanitize_atom(allergy_ok_raw)
        q = list(prolog.query(f"predict_care({cost}, {kids_atom}, {allergy_atom}, Time)."))
        if q:
            return q[0]['Time']
        return "N/A"
    except Exception as e:
        app.logger.error("Prolog predict_care error: %s", e)
        return f"Error: {e}"

@app.route("/clustering_form", methods=["GET"])
def clustering_form():
    """Show clustering form"""
    return render_template("clustering_form.html")

@app.route("/clustering_predict", methods=["POST"])
def clustering_predict():
    """Perform clustering and compare with Prolog"""
    try:
        kids_ok = request.form.get("kids_ok")
        cost = int(request.form.get("cost"))
        pet_type = request.form.get("type")
        allergy_ok = request.form.get("allergy_ok")
        housing_need = request.form.get("housing_need")
        
        result = compare_prolog_clustering(kids_ok, cost, pet_type, allergy_ok, housing_need)
        
        return render_template(
            "clustering_result.html",
            prolog_pet=result["Prolog_Suggested"],
            prolog_time=result["Prolog_Time"],
            clustering_pet=result["Cluster_Suggested"],
            cluster_time=result["Cluster_Time"],
            mismatch=result["Mismatch"],
            Cluster_Members=result["Cluster_Members"],
            All_Clusters_Detailed=result["All_Clusters_Detailed"],
            Cluster_Statistics=result["Cluster_Statistics"],
            Silhouette_Score=result["Silhouette_Score"],
            Davies_Bouldin_Index=result["Davies_Bouldin_Index"],
            Input_Cluster=result["Input_Cluster"],
            Total_Clusters=result["Total_Clusters"],
            Total_Pets=result["Total_Pets"],
            kids_ok=kids_ok,
            cost=cost,
            pet_type=pet_type,
            allergy_ok=allergy_ok,
            housing_need=housing_need,
            Elbow_Plot=result["Elbow_Plot"],
            WCSS_Values=result["WCSS_Values"],
            K_Values=result["K_Values"],
            Cluster_Plot=result["Cluster_Plot"]
        )
    except Exception as e:
        app.logger.error(f"Clustering error: {e}")
        return f"Error in clustering: {str(e)}", 500


def compare_prolog_clustering(kids_ok, cost, pet_type, allergy_ok, housing_need):
    """Compare Prolog and clustering recommendations - FIXED VERSION based on diet planning"""
    df = export_regression_data()

    for col in ['kids_ok', 'type', 'allergy_ok', 'housing_need', 'pet']:
        df[col] = df[col].astype(str).str.strip()

    df_encoded = df.copy()

    encoders = {}
    for col in ['kids_ok', 'type', 'allergy_ok', 'housing_need']:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col])
        encoders[col] = le

    feature_order = ['kids_ok', 'cost', 'type', 'allergy_ok', 'housing_need']
    X = df_encoded[feature_order].copy()
    
    print(f"Encoded features shape: {X.shape}")
    print(f"Sample encoded data:")
    print(df_encoded[feature_order].head())
    
    K = range(1, min(8, len(X) + 1))
    WCSS = []
    
    for k in K:
        if k <= len(X):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X)
            WCSS.append(kmeans.inertia_)
        else:
            WCSS.append(0)

    optimal_k = min(3, len(X) // 2) if len(X) >= 6 else max(2, len(X) // 2)

    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    df_encoded['cluster'] = kmeans.fit_predict(X)
    df['cluster'] = df_encoded['cluster']

    if optimal_k > 1:
        silhouette = round(silhouette_score(X, df_encoded['cluster']), 2)
        db_index = round(davies_bouldin_score(X, df_encoded['cluster']), 2)
    else:
        silhouette = "N/A"
        db_index = "N/A"
    
    print(f"Clustering completed: {optimal_k} clusters, Silhouette: {silhouette}")

    input_data = {}
    for col, value in zip(['kids_ok', 'type', 'allergy_ok', 'housing_need'], 
                          [kids_ok, pet_type, allergy_ok, housing_need]):
        le = encoders[col]
        input_value = str(value).strip()
        if input_value in le.classes_:
            input_data[col] = le.transform([input_value])[0]
        else:
            input_data[col] = 0
            print(f"Warning: {input_value} not found in {col} classes, using default")
    
    input_data['cost'] = float(cost)
    
    print(f"Input encoded: {input_data}")

    input_df = pd.DataFrame([input_data])
    input_df = input_df[feature_order] 
    
    cluster_label = kmeans.predict(input_df)[0]
    
    print(f"Assigned to cluster: {cluster_label}")

    cluster_data = df[df['cluster'] == cluster_label]
    cluster_pets = cluster_data['pet'].value_counts()
    cluster_suggested = cluster_pets.index[0] if len(cluster_pets) > 0 else "N/A"

    suggested_time = cluster_data[cluster_data['pet'] == cluster_suggested]['care_time'].mean()
    suggested_time = round(suggested_time, 2) if not pd.isna(suggested_time) else "N/A"
    
    print(f"Cluster suggested: {cluster_suggested}")
    
    cluster_members_with_time = []
    for pet in cluster_data['pet'].unique():
        pet_time = cluster_data[cluster_data['pet'] == pet]['care_time'].mean()
        cluster_members_with_time.append({
            'pet': pet,
            'avg_time': round(pet_time, 2) if not pd.isna(pet_time) else "N/A"
        })
    
    try:
        query = f"predict_pet({cost}, {kids_ok}, {allergy_ok}, {sanitize_atom(pet_type)}, {sanitize_atom(housing_need)}, Pet)."
        results = list(prolog.query(query))
        prolog_pet = str(results[0]['Pet']).strip() if results else "N/A"
        
        if prolog_pet != "N/A":
            time_query = f"care_time({prolog_pet}, Minutes)."
            time_results = list(prolog.query(time_query))
            prolog_time = time_results[0]['Minutes'] if time_results else "N/A"
        else:
            prolog_time = "N/A"
    except Exception as e:
        app.logger.error(f"Prolog query error: {e}")
        prolog_pet = "N/A"
        prolog_time = "N/A"

    mismatch = prolog_pet != cluster_suggested

    all_clusters_detailed = {}
    cluster_statistics = {}
    
    for c in range(kmeans.n_clusters):
        cluster_df = df[df['cluster'] == c]
        cluster_pets_list = []
        
        for pet in cluster_df['pet'].unique():
            pet_data = cluster_df[cluster_df['pet'] == pet]
            pet_time = pet_data['care_time'].mean()
            pet_count = len(pet_data)
            
            cluster_pets_list.append({
                'pet': pet,
                'avg_time': round(pet_time, 2) if not pd.isna(pet_time) else "N/A",
                'count': pet_count
            })

        cluster_pets_list.sort(key=lambda x: x['count'], reverse=True)
        all_clusters_detailed[c] = cluster_pets_list

        cluster_statistics[c] = {
            'total_pets': len(cluster_df),
            'unique_pets': len(cluster_pets_list),
            'avg_time': round(cluster_df['care_time'].mean(), 2) if len(cluster_df) > 0 else "N/A",
            'min_time': round(cluster_df['care_time'].min(), 2) if len(cluster_df) > 0 else "N/A",
            'max_time': round(cluster_df['care_time'].max(), 2) if len(cluster_df) > 0 else "N/A"
        }
    
    plt.figure(figsize=(10, 6))

    actual_K = list(K)[:len(WCSS)]
    plt.plot(actual_K, WCSS, 'bo-', markersize=8, linewidth=2, label='WCSS')

    plt.axvline(x=optimal_k, color='red', linestyle='--', linewidth=2, 
                label=f'Chosen K = {optimal_k}')
    
    plt.title('Elbow Method for Optimal K Selection', fontsize=14, fontweight='bold')
    plt.xlabel('Number of Clusters (K)', fontsize=12)
    plt.ylabel('Within-Cluster Sum of Squares (WCSS)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    elbow_img = io.BytesIO()
    plt.savefig(elbow_img, format='png', dpi=100, bbox_inches='tight')
    elbow_img.seek(0)
    elbow_plot_url = base64.b64encode(elbow_img.getvalue()).decode('utf8')
    plt.close()

    cluster_plot_url = create_cluster_visualization(
        df_encoded, kmeans, cluster_label, optimal_k, 
        cluster_statistics, silhouette, feature_order
    )
    
    return {
        "Prolog_Suggested": prolog_pet,
        "Prolog_Time": prolog_time,
        "Cluster_Suggested": cluster_suggested,
        "Cluster_Time": suggested_time,
        "Cluster_Members": cluster_members_with_time,
        "All_Clusters_Detailed": all_clusters_detailed,
        "Cluster_Statistics": cluster_statistics,
        "Mismatch": mismatch,
        "Silhouette_Score": silhouette,
        "Davies_Bouldin_Index": db_index,
        "Input_Cluster": cluster_label,
        "Total_Clusters": optimal_k,
        "Total_Pets": len(df),
        "Elbow_Plot": elbow_plot_url,
        "WCSS_Values": WCSS,
        "K_Values": list(K)[:len(WCSS)],
        "Cluster_Plot": cluster_plot_url
    }


def create_cluster_visualization(df_encoded, kmeans, cluster_label, optimal_k, 
                                cluster_statistics, silhouette, feature_order):
    """Create 2D visualization of pet clusters with all pet labels"""

    X = df_encoded[feature_order].copy()

    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X)

    plt.figure(figsize=(16, 12))

    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFA07A', '#98D8C8']

    for cluster_id in range(optimal_k):
        cluster_mask = df_encoded['cluster'] == cluster_id
        cluster_points = X_2d[cluster_mask]
        cluster_time = cluster_statistics[cluster_id]['avg_time']
        
        original_pets = df_encoded[cluster_mask]['pet'].values

        plt.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                   c=colors[cluster_id % len(colors)], 
                   label=f'Cluster {cluster_id} (Avg: {cluster_time} min)', 
                   s=100, alpha=0.7, edgecolors='black', linewidth=0.8)

        for i, (x, y) in enumerate(cluster_points):
            pet_name = original_pets[i]
            if isinstance(pet_name, bytes):
                pet_name = pet_name.decode('utf-8')
            pet_name = str(pet_name).replace("b'", "").replace("'", "")

            if len(pet_name) > 20:
                pet_name = pet_name[:20] + "..."
            
            plt.annotate(pet_name, 
                        (x, y), 
                        xytext=(5, 5), 
                        textcoords='offset points',
                        fontsize=8, 
                        alpha=0.8,
                        bbox=dict(boxstyle="round,pad=0.3", 
                                 facecolor=colors[cluster_id % len(colors)], 
                                 alpha=0.7,
                                 linewidth=0.5),
                        arrowprops=dict(arrowstyle="->", 
                                      color=colors[cluster_id % len(colors)], 
                                      alpha=0.6,
                                      linewidth=0.5))

        if len(cluster_points) > 0:
            center = cluster_points.mean(axis=0)
            plt.scatter(center[0], center[1], 
                       c=colors[cluster_id % len(colors)], 
                       marker='X', s=300, edgecolors='black', linewidth=2,
                       label=f'Cluster {cluster_id} Center')

    user_cluster_mask = df_encoded['cluster'] == cluster_label
    user_points = X_2d[user_cluster_mask]
    user_pets = df_encoded[user_cluster_mask]['pet'].values
    
    if len(user_points) > 0:
        plt.scatter(user_points[:, 0], user_points[:, 1], 
                   c='gold', marker='*', s=300, 
                   label=f'Your Pets (Cluster {cluster_label})', 
                   edgecolors='black', linewidth=2, zorder=5)

        for i, (x, y) in enumerate(user_points):
            pet_name = user_pets[i]
            if isinstance(pet_name, bytes):
                pet_name = pet_name.decode('utf-8')
            pet_name = str(pet_name).replace("b'", "").replace("'", "")
            
            if len(pet_name) > 20:
                pet_name = pet_name[:20] + "..."
            
            plt.annotate(f"⭐ {pet_name}", 
                        (x, y), 
                        xytext=(8, 8), 
                        textcoords='offset points',
                        fontsize=9, 
                        fontweight='bold',
                        bbox=dict(boxstyle="round,pad=0.4", 
                                 facecolor='gold', 
                                 alpha=0.9,
                                 edgecolor='black',
                                 linewidth=1),
                        arrowprops=dict(arrowstyle="->", 
                                      color='black', 
                                      alpha=0.8,
                                      linewidth=1))
    
    plt.title(f'🐾 Pet Clustering Visualization - All {len(df_encoded)} Pets\n'
              f'Clustered by Kids OK, Cost, Type, Allergy OK, and Housing Need', 
              fontsize=16, fontweight='bold', pad=25)
    plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=11)
    plt.grid(True, alpha=0.2)

    stats_text = (
        f'📊 CLUSTER STATISTICS:\n'
        f'• Total Pets: {len(df_encoded)}\n'
        f'• Total Clusters: {optimal_k}\n'
        f'• Your Cluster: {cluster_label}\n'
        f'• Silhouette Score: {silhouette}\n\n'
    )
    
    for c in range(optimal_k):
        stats_text += (
            f'Cluster {c}: {cluster_statistics[c]["total_pets"]} pets\n'
            f'  Time: {cluster_statistics[c]["avg_time"]} avg\n'
            f'  Range: {cluster_statistics[c]["min_time"]}-{cluster_statistics[c]["max_time"]} min\n\n'
        )
    
    plt.figtext(0.02, 0.02, stats_text, fontsize=10, 
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
    
    plt.tight_layout()
    
    img = io.BytesIO()
    plt.savefig(img, format='png', dpi=150, bbox_inches='tight', facecolor='white')
    img.seek(0)
    cluster_plot_url = base64.b64encode(img.getvalue()).decode('utf8')
    plt.close()
    
    return cluster_plot_url

@app.route("/")
def form():
    pets = []
    try:
        q = list(prolog.query("pet_list(L).", maxresult=1))
        if q:
            pets = prolog_list_to_py(q[0].get("L"))
    except Exception:
        pets = []
    return render_template("form.html", pets=pets)

@app.route("/result", methods=["POST"])
def result():
    home = sanitize_atom(request.form.get("home", "apartment"))
    family = int(request.form.get("family", 2))
    time_avail = int(request.form.get("time", 10))
    budget = int(request.form.get("budget", 3000))
    allergy = sanitize_atom(request.form.get("allergy", "no"))
    pref = sanitize_atom(request.form.get("pref", "any"))
    house_ready = sanitize_atom(request.form.get("house_ready", "none"))

    for f in ["home_type","family_size","time_available","budget","allergy_safe","pet_pref","housing_ready"]:
        try:
            list(prolog.query(f"retractall({f}(_))."))
        except Exception:
            pass
    for f,v in [("home_type",home),("family_size",family),("time_available",time_avail),
                ("budget",budget),("allergy_safe",allergy),("pet_pref",pref),("housing_ready",house_ready)]:
        try:
            prolog.assertz(f"{f}({v})")
        except Exception as e:
            app.logger.debug("assertz failed: %s", e)

    recommended = []
    try:
        res = list(prolog.query("recommend_all(Pet)."))
        unique = list({r["Pet"] for r in res})
    except Exception:
        unique = []

    for pet in unique:
        try:
            care_q = list(prolog.query(f"care_list({pet}, L).", maxresult=1))
            care = prolog_list_to_py(care_q[0]["L"]) if care_q else []
        except Exception:
            care = []
        tasks = len(care)
        care_time_val = tasks * 10
        free_time = max(0, time_avail - care_time_val)
        chart = generate_pie_chart(str(pet), care_time_val, free_time)
        recommended.append({"name": str(pet), "care": care, "tasks": tasks, "chart": chart})
    return render_template("result.html", recommended_pets=recommended)


@app.route('/a_star_pet_form', methods=['GET'])
def a_star_pet_form():
    return render_template('astar_pet_form.html')

@app.route('/a_star_pet_result', methods=['POST'])
def a_star_pet_result():
    prolog = Prolog()
    consult_kb(prolog)  
    try:
        start_pet = sanitize_atom(request.form.get('start_pet', 'none'))
        goal_pet = sanitize_atom(request.form.get('goal_pet', ''))
        budget = int(request.form.get('budget', 5000))
        time_available = int(request.form.get('time', 1))
    except ValueError:
        return render_template("astar_pet_result.html", error="Invalid input for Budget or Time.")
    query = f"a_star_pet({start_pet}, {goal_pet}, {budget}, {time_available}, Path, Cost)."
    
    try:
        results = list(prolog.query(query))       
        if results:
            optimal = results[0]
            path = prolog_list_to_py(optimal['Path'])
            total_cost = optimal['Cost']

            path_details = []
            for pet in path:
                if pet == 'none':
                    path_details.append({'name': 'none', 'cost': 0, 'care_time': 0, 'type': 'N/A', 'kids_ok': 'N/A', 'allergy_ok': 'N/A'})
                    continue
                pet_query = f"pet({pet}, _, KidsOk, CostVal, Type, AllergyOk, Need)."
                pet_info = list(prolog.query(pet_query))
                care_query = f"care_time({pet}, Minutes)."
                care_results = list(prolog.query(care_query))
                
                if pet_info and care_results:
                    path_details.append({
                        'name': str(pet),
                        'type': str(pet_info[0]['Type']),
                        'cost': int(pet_info[0].get('CostVal', 0)), 
                        'care_time': int(care_results[0]['Minutes']),
                        'kids_ok': str(pet_info[0]['KidsOk']),
                        'allergy_ok': str(pet_info[0]['AllergyOk'])
                    })
                else: 
                     path_details.append({'name': str(pet), 'cost': 0, 'care_time': 0, 'type': 'N/A', 'kids_ok': 'N/A', 'allergy_ok': 'N/A'})
            graph_filename = "astar_pet_graph.png"           
            return render_template(
                "astar_pet_result.html",
                path=path,
                path_details=path_details,
                total_cost=total_cost,
                start_pet=start_pet,
                goal_pet=goal_pet,
                budget=budget,
                time_available=time_available,
                graph_url=url_for('static', filename=graph_filename)
            )
        else:
            return render_template("astar_pet_result.html", error=f"No path found from {start_pet} to {goal_pet} within the constraints.")
            
    except Exception as e:
        return render_template("astar_pet_result.html", error=f"A* search error (Prolog failure): {str(e)}")

def create_astar_visualization(path, path_details, total_cost, filename):
    try:
        dot = graphviz.Digraph(comment='A* Pet Selection Path')
        dot.attr(rankdir='LR')
        dot.attr('node', shape='box', style='filled', fontname='Arial', fontsize='10')
        dot.attr('edge', fontname='Arial', fontsize='9')       
        node_map = {}        
        for i, pet in enumerate(path):
            current_detail = next((d for d in path_details if d['name'] == pet), {'cost': 0, 'care_time': 0, 'type': 'N/A'})
            cost = current_detail['cost']
            care = current_detail['care_time']
            node_name = f"N{i}_{pet}"
            node_map[pet] = node_name
            
            if i == 0:
                label = f"START\n{pet.capitalize()}"
                fillcolor = 'lightgreen'
            elif i == len(path) - 1:
                label = f"GOAL\n{pet.capitalize()}\nCare: {care} min"
                fillcolor = 'lightcoral'
            else:
                label = f"{pet.capitalize()}\nCare: {care} min"
                fillcolor = 'lightblue'               
            dot.node(node_name, label=label, fillcolor=fillcolor)           
            if i > 0:
                prev_pet = path[i-1]
                prev_node_name = node_map[prev_pet]
                edge_label = f"Cost: ₹{cost}" 
                dot.edge(prev_node_name, node_name, label=edge_label, penwidth='2')
        
        dot.attr(label=f'Optimal Path Cost: ₹{total_cost}')        
        full_path = f"static/{filename}"
        dot.render(full_path.replace('.png', ''), format='png', cleanup=True)
        return filename
           
    except Exception as e:
        app.logger.error(f"Graph creation error: {e}")
        return None

@app.route('/ao_star_pet_form', methods=['GET'])
def ao_star_pet_form():
    return render_template('aostar_pet_form.html')

@app.route('/ao_star_pet_result', methods=['POST'])
def ao_star_pet_result():
    prolog = Prolog()
    consult_kb(prolog)   
    try:
        goal = sanitize_atom(request.form.get('goal', 'maintenance'))
        budget = int(request.form.get('budget', 4000))
        time_available = int(request.form.get('time', 1)) 
        preference = sanitize_atom(request.form.get('preference', 'any'))
    except ValueError:
        return render_template("aostar_pet_result.html", error="Invalid input for Budget or Time.")
    query = f"ao_star_pet({goal}, {budget}, {time_available}, {preference}, Strategy, Cost)."   
    try:
        results = list(prolog.query(query))
        
        if results:
            optimal = results[0]
            strategy_result = str(optimal['Strategy'])
            total_cost = optimal['Cost']
            parts = strategy_result.split(':')
            pet_name = parts[0]
            actions = parts[1]
            strategy_cost = parts[2]            
            strategy_details = [{
                'pet': pet_name,
                'action': actions,
                'cost': strategy_cost
            }]
            
            graph_filename = "aostar_pet_graph.png"           
            return render_template(
                "aostar_pet_result.html",
                strategy_details=strategy_details,
                total_cost=total_cost,
                goal=goal,
                budget=budget,
                time_available=time_available,
                preference=preference,
                graph_url=url_for('static', filename=graph_filename)
            )
        else:
            return render_template("aostar_pet_result.html", error="No optimal strategy found for your constraints.")
            
    except Exception as e:
        return render_template("aostar_pet_result.html", error=f"AO* search error (Prolog failure): {str(e)}")
    
def create_aostar_visualization(strategy_result, total_cost, goal, filename):
    try:
        parts = strategy_result.split(':')
        pet_name = parts[0]
        actions = parts[1].replace(',', ', ')
        step_cost = parts[2]      
        dot = graphviz.Digraph(comment='AO* Pet Care Strategy')
        dot.attr(rankdir='TB', splines='ortho')
        dot.attr('node', shape='box', style='filled', fontname='Arial')
        dot.node('root', f"GOAL: {goal.upper()}", fillcolor='#f0f8ff', shape='ellipse')
        node_label = f"Optimal Strategy\n({pet_name.upper()})"
        dot.node('strategy_node', node_label, fillcolor='#d4edda')
        dot.edge('root', 'strategy_node', label=f'Min Cost: ₹{total_cost}/month', color='#28a745', penwidth='2')
        dot.node('and_node', '', shape='point', width='0.1', height='0.1', fillcolor='black')
        dot.edge('strategy_node', 'and_node', label='Requires ALL actions', style='dashed', arrowhead='none')

        action_list = actions.split(', ')
        
        for i, action in enumerate(action_list):
            action_label = f"{action.replace('_', ' ').capitalize()}"
            dot.node(f'action_{i}', action_label, fillcolor='#ffecb5')
            dot.edge('and_node', f'action_{i}')
        dot.attr(label=f'AO* Optimal Strategy: {pet_name.upper()}')       
        full_path = f"static/{filename}"
        dot.render(full_path.replace('.png', ''), format='png', cleanup=True)
        return filename       
    except Exception as e:
        app.logger.error(f"AO* graph creation error: {e}")
        return None

PETS = ["dog_labrador", "dog_pug", "cat_siamese", "parrot_macaw", "goldfish"]
N_STATES = 3 * 2 * 2 * 3
agent = None
agent_trained = False

def get_state(budget, family, allergy, time_avail):
    budget_lvl = 0 if budget < 2000 else (1 if budget < 4000 else 2)
    family_lvl = 0 if family < 4 else 1
    allergy_lvl = 1 if str(allergy).lower() == "yes" else 0
    time_lvl = 0 if time_avail < 5 else (1 if time_avail < 10 else 2)
    return (budget_lvl, family_lvl, allergy_lvl, time_lvl)

def state_to_index(state_tuple):
    b, f, a, t = state_tuple
    return int((b * 12) + (f * 6) + (a * 3) + t)

def index_to_state(idx):
    t = idx % 3
    idx //= 3
    a = idx % 2
    idx //= 2
    f = idx % 2
    idx //= 2
    b = idx
    return (b, f, a, t)

def time_daily_to_weekly(hours_per_day):
    try:
        h = float(hours_per_day)
    except Exception:
        h = 1.0
    return max(0.0, h * 7.0)

def reward_for(pet, state_idx):
    b, f, a, t = index_to_state(state_idx)
    constraints = {
        "dog_labrador":{"budget":2,"family":0,"allergy":0,"time":2},
        "dog_pug":{"budget":1,"family":0,"allergy":0,"time":1},
        "cat_siamese":{"budget":1,"family":0,"allergy":0,"time":1},
        "parrot_macaw":{"budget":1,"family":1,"allergy":1,"time":0},
        "goldfish":{"budget":0,"family":1,"allergy":1,"time":0}
    }
    c = constraints.get(pet, {})
    reward = 10
    if b < c.get("budget", 1):
        reward -= 10
    if t < c.get("time", 1):
        reward -= 10
    if a == 1 and pet in ["dog_labrador", "dog_pug", "cat_siamese"]:
        reward -= 5
    if pet == "dog_labrador" and f == 1:
        reward += 2
    if reward == 10:
        reward += 5
    return reward

class QLearningAgent:
    def __init__(self, n_states, actions, alpha=0.5, gamma=0.9, epsilon=0.1):
        self.n_states = n_states
        self.actions = list(actions)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = np.zeros((n_states, len(actions)), dtype=float)

    def choose_action_index(self, state_idx):
        if random.random() < self.epsilon:
            return random.randrange(len(self.actions))
        return int(np.argmax(self.q_table[state_idx]))

    def choose_action(self, state_idx):
        idx = self.choose_action_index(state_idx)
        return self.actions[idx]

    def update(self, state_idx, action_idx, reward, next_state_idx):
        best_next = np.max(self.q_table[next_state_idx])
        old = self.q_table[state_idx, action_idx]
        self.q_table[state_idx, action_idx] += self.alpha * (reward + self.gamma * best_next - old)

    def reset_q_table(self):
        self.q_table = np.zeros_like(self.q_table)

    def get_q_table(self):
        return self.q_table.copy()

def train_agent(agent_obj, episodes=1000, max_steps_per_episode=10):
    for ep in range(episodes):
        b = random.choice([0,1,2])
        f = random.choice([0,1])
        a = random.choice([0,1])
        t = random.choice([0,1,2])
        state_tuple = (b,f,a,t)
        state_idx = state_to_index(state_tuple)
        for step in range(max_steps_per_episode):
            action_idx = agent_obj.choose_action_index(state_idx)
            pet = PETS[action_idx]
            r = reward_for(pet, state_idx)
            next_b = min(2, max(0, state_tuple[0] + random.choice([-1,0,1])))
            next_t = min(2, max(0, state_tuple[3] + random.choice([-1,0,1])))
            next_state = (next_b, state_tuple[1], state_tuple[2], next_t)
            next_idx = state_to_index(next_state)
            agent_obj.update(state_idx, action_idx, r, next_idx)
            state_idx = next_idx
            state_tuple = next_state
            if r >= 15 and step > 0:
                break
    return agent_obj

def recommend_qlearning(budget, family, allergy, time_per_day):
    global agent, agent_trained
    weekly = time_daily_to_weekly(time_per_day)
    if agent is None or not agent_trained:
        if weekly >= 70 and budget >= 4000:
            return "dog_labrador"
        if weekly >= 35 and budget >= 2000:
            return "dog_pug"
        return "goldfish"
    s_tuple = get_state(budget, family, allergy, weekly)
    s_idx = state_to_index(s_tuple)
    if not (0 <= s_idx < N_STATES):
        return "goldfish"
    return agent.choose_action(s_idx)

if agent is None:
    agent = QLearningAgent(N_STATES, PETS, alpha=0.5, gamma=0.9, epsilon=0.1)

@app.route("/qlearn", methods=["GET", "POST"])
def qlearn_route():
    global agent, agent_trained
    context = {"budget": 3000, "family": 2, "allergy": "no", "time": 10, "qpet": None, "error": None, "agent_trained": agent_trained}
    if request.method == "POST":
        try:
            context["budget"] = int(request.form.get("budget", context["budget"]))
            context["family"] = int(request.form.get("family", context["family"]))
            context["allergy"] = request.form.get("allergy", context["allergy"])
            context["time"] = float(request.form.get("time", context["time"]))
            pet = recommend_qlearning(context["budget"], context["family"], context["allergy"], context["time"])
            context["qpet"] = pet
        except Exception as e:
            context["error"] = f"Invalid input or error: {e}"
    return render_template("form.html", **context)

@app.route("/q_learning_simulate", methods=["GET", "POST"])
def q_learning_simulate():
    global agent, agent_trained
    if request.method == "POST":
        try:
            episodes = int(request.form.get("episodes", 1000))
        except Exception:
            episodes = 1000
        seed_val = request.form.get("seed", None)
        if seed_val:
            try:
                seed_i = int(seed_val); random.seed(seed_i); np.random.seed(seed_i)
            except Exception:
                pass
        if agent is None:
            agent = QLearningAgent(N_STATES, PETS, alpha=0.5, gamma=0.9, epsilon=0.1)
        else:
            agent.reset_q_table()
        t0 = time.time()
        train_agent(agent, episodes=episodes, max_steps_per_episode=10)
        duration = time.time() - t0
        agent_trained = True
        q_table = agent.get_q_table()
        policy = {str(index_to_state(s_idx)): PETS[int(np.argmax(q_table[s_idx]))] for s_idx in range(N_STATES)}
        comparison = {"avg_q": float(np.mean(q_table)), "max_q": float(np.max(q_table)), "episodes": episodes, "duration_s": f"{duration:.2f}"}
        return render_template("q_learning_results.html", q_table=q_table.tolist(), q_table_pets=PETS, policy=policy, comparison=comparison)
    if not agent_trained:
        return render_template(url_for('qlearn_route'))
    q_table = agent.get_q_table()
    policy = {str(index_to_state(s_idx)): PETS[int(np.argmax(q_table[s_idx]))] for s_idx in range(N_STATES)}
    comparison = {"avg_q": float(np.mean(q_table)), "max_q": float(np.max(q_table)), "episodes": "previous", "duration_s": "N/A"}
    return render_template("q_learning_results.html", q_table=q_table.tolist(), q_table_pets=PETS, policy=policy, comparison=comparison)

if __name__ == "__main__":
    consult_kb(prolog)
    app.run(debug=True)