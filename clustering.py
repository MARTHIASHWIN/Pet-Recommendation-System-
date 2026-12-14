# clustering_app.py
"""
Complete clustering Flask app that:
 - exports pet data from a Prolog KB (pets.pl)
 - runs KMeans clustering and PCA visualization
 - compares cluster-based recommendation vs Prolog rule-based recommendation
 - includes robust Prolog lookup that tries multiple predicate signatures and falls back to scanning pet/7 facts
 - provides a debug route and a route to return the uploaded file path (developer-specified)
 
Place your templates (clustering_form.html and clustering_result.html) into a templates/ folder next to this script.
Ensure your Prolog KB (pets.pl) is in the same directory or update PROLOG_FILES.
"""

import os
import re
import io
import base64
import logging
import uuid
import math
import time
from flask import Flask, render_template, request, url_for, redirect, send_file, jsonify
from pyswip import Prolog
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

# ---------------------------
# Config / Paths
# ---------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
STATIC_DIR = os.path.join(BASE_DIR, "static")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)

# Uploaded file path (from your session) — developer instruction
UPLOADED_APP_PATH = "/mnt/data/appp.txt"

PROLOG_FILES = ["pets.pl"]  # adjust if your prolog KB has a different name

# ---------------------------
# Flask + logging + Prolog
# ---------------------------
app = Flask(__name__, template_folder="templates")
logging.basicConfig(level=logging.INFO)
app.logger.setLevel(logging.DEBUG)

prolog = Prolog()
for f in PROLOG_FILES:
    try:
        path = os.path.join(BASE_DIR, f)
        prolog.consult(path)
        app.logger.info("Consulted Prolog file: %s", path)
    except Exception as e:
        app.logger.warning("Could not consult Prolog file %s: %s", f, e)

# ---------------------------
# Helpers
# ---------------------------
def sanitize_atom(name: str) -> str:
    """Make safe Prolog atom or number literal"""
    if name is None:
        return "''"
    s = str(name).strip()
    if re.fullmatch(r'-?\d+(\.\d+)?', s):
        return s
    token = s.lower().replace(" ", "_")
    if re.match(r'^[a-z_][a-z0-9_]*$', token):
        return token
    # fallback to quoted atom
    return "'" + s.replace("'", "\\'") + "'"

def prolog_list_to_py(pl_obj):
    """Convert simple Prolog list or string to Python list of strings"""
    if pl_obj is None:
        return []
    if isinstance(pl_obj, list):
        return [str(x) for x in pl_obj]
    s = str(pl_obj).strip()
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [p.strip() for p in inner.split(",")]
    return [s]

def export_regression_data():
    """
    Query Prolog for pet facts and care_time facts and return DataFrame.
    Expected Prolog facts:
      pet(Name, _, KidsOk, Cost, Type, AllergyOk, Need).
      care_time(Name, Minutes).
    """
    rows = []
    try:
        q = list(prolog.query("pet(Pet, _, KidsOk, Cost, Type, AllergyOk, Need), care_time(Pet, Minutes)."))
        for r in q:
            try:
                rows.append({
                    "pet": str(r.get("Pet")),
                    "kids_ok": str(r.get("KidsOk")),
                    "cost": float(r.get("Cost")),
                    "type": str(r.get("Type")),
                    "allergy_ok": str(r.get("AllergyOk")),
                    "housing_need": str(r.get("Need")),
                    "care_time": float(r.get("Minutes"))
                })
            except Exception:
                continue
    except Exception as e:
        app.logger.debug("export_regression_data: prolog query failed: %s", e)

    df = pd.DataFrame(rows)
    if not df.empty:
        # keep local CSV for debugging if you want
        try:
            df.to_csv(os.path.join(DATA_DIR, "pets_regression.csv"), index=False)
        except Exception:
            pass
    return df

def dataframe_summary_for_debug(df, limit=5):
    try:
        return df.head(limit).to_dict(orient="records")
    except Exception:
        return []

def encode_features_for_clustering(df, cols_to_encode):
    encoders = {}
    df_local = df.copy()
    for col in cols_to_encode:
        le = LabelEncoder()
        df_local[col] = le.fit_transform(df_local[col].astype(str))
        encoders[col] = le
    return df_local, encoders

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    buf.seek(0)
    encoded = base64.b64encode(buf.getvalue()).decode("utf8")
    plt.close(fig)
    return encoded


def get_prolog_prediction_by_trying_signatures(cost, kids_ok, allergy_ok, pet_type=None, housing_need=None):
    try:
        cost_val = int(cost)
    except Exception:
        cost_val = cost
    a_kids = sanitize_atom(kids_ok)
    a_allergy = sanitize_atom(allergy_ok)
    a_type = sanitize_atom(pet_type) if pet_type is not None else None
    a_need = sanitize_atom(housing_need) if housing_need is not None else None

    queries_to_try = [
        f"predict_pet({cost_val}, {a_kids}, {a_allergy}, Pet).",
        f"predict_pet({cost_val}, {a_kids}, {a_type if a_type else a_allergy}, Pet).",
        f"predict_pet({a_kids}, {cost_val}, {a_allergy}, Pet).",
        f"predict_pet({cost_val}, {a_kids}, {a_type if a_type else 'Type'}, {a_need if a_need else 'Need'}, Pet).",
    ]

    for q_str in queries_to_try:
        try:
            q = list(prolog.query(q_str))
            if q:
                pet_val = q[0].get("Pet")
                if pet_val is None:
                    continue
                pet_str = str(pet_val)
                try:
                    tq = list(prolog.query(f"care_time({pet_val}, Minutes)."))
                    if tq:
                        return pet_str, tq[0]['Minutes']
                    return pet_str, "N/A"
                except Exception:
                    return pet_str, "N/A"
        except Exception:
            continue
    try:
        candidates = []
        for r in prolog.query("pet(Pet, _, KidsVal, CostVal, TypeVal, AllergyVal, NeedVal)."):
            try:
                match_score = 0
                try:
                    c_cost = float(r.get("CostVal"))
                except Exception:
                    c_cost = None
                if c_cost is not None and isinstance(cost_val, (int, float)):
                    diff = abs(c_cost - float(cost_val))
                    if diff <= 0.3 * max(1.0, float(cost_val)):
                        match_score += 3
                    match_score += max(0, int(3 - (diff / max(1.0, float(cost_val)) * 3)))
                if str(r.get("KidsVal")).lower() == str(kids_ok).lower():
                    match_score += 2
                if allergy_ok and str(r.get("AllergyVal")).lower() == str(allergy_ok).lower():
                    match_score += 2
                if pet_type and str(r.get("TypeVal")).lower() == str(pet_type).lower():
                    match_score += 1
                candidates.append((match_score, r))
            except Exception:
                continue
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            best = candidates[0][1]
            pet = best.get("Pet")
            try:
                tq = list(prolog.query(f"care_time({pet}, Minutes)."))
                t = tq[0]['Minutes'] if tq else "N/A"
            except Exception:
                t = "N/A"
            return str(pet), t
    except Exception:
        pass
    return "N/A", "N/A"
def choose_optimal_k(X, k_min=2, k_max=6):

    Ks = list(range(k_min, min(k_max, len(X)) + 1))
    WCSS = []
    for k in Ks:
        try:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            km.fit(X)
            WCSS.append(float(km.inertia_))
        except Exception as e:
            WCSS.append(float("nan"))
    return Ks, WCSS

def create_elbow_plot(Ks, WCSS):
    fig, ax = plt.subplots(figsize=(8,4))
    ax.plot(Ks, WCSS, marker='o', linewidth=2)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("WCSS (inertia)")
    ax.set_title("Elbow Method (WCSS) — choose k")
    ax.grid(True, alpha=0.3)
    return fig_to_base64(fig)

def create_cluster_pca_plot(X_encoded, df_encoded, kmeans, user_cluster_label):

    pca = PCA(n_components=2)
    X2 = pca.fit_transform(X_encoded)
    fig, ax = plt.subplots(figsize=(10, 7))

    cmap = plt.get_cmap("tab10")
    n_clusters = kmeans.n_clusters
    for c in range(n_clusters):
        mask = df_encoded['cluster'] == c
        pts = X2[mask.values]
        if pts.size == 0:
            continue
        ax.scatter(pts[:,0], pts[:,1], s=90, alpha=0.75, label=f"Cluster {c}", c=[cmap(c % 10)])
        names = df_encoded.loc[mask, 'pet'].astype(str).values
        for i, (x,y) in enumerate(pts):
            if i < 6:
                name = str(names[i])
                ax.annotate(name, (x,y), xytext=(4,4), textcoords='offset points', fontsize=8, alpha=0.9)

    mask_u = df_encoded['cluster'] == user_cluster_label
    pts_u = X2[mask_u.values]
    if pts_u.size > 0:
        ax.scatter(pts_u[:,0], pts_u[:,1], s=260, marker="*", edgecolors="black", facecolors="gold", label="Your cluster", zorder=5)

    ax.set_title("Clusters projected to 2D by PCA")
    ax.set_xlabel(f"PCA 1 ({pca.explained_variance_ratio_[0]:.2%} var)")
    ax.set_ylabel(f"PCA 2 ({pca.explained_variance_ratio_[1]:.2%} var)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.grid(True, alpha=0.2)
    return fig_to_base64(fig)

def compare_prolog_clustering(kids_ok, cost, pet_type, allergy_ok, housing_need):

    df = export_regression_data()
    if df.empty:
        raise RuntimeError("No data exported from Prolog for clustering (df empty). Ensure pets.pl contains pet(...) and care_time(...) facts.")

    for c in ['pet','kids_ok','type','allergy_ok','housing_need']:
        df[c] = df[c].astype(str).str.strip()

    cols_to_encode = ['kids_ok','type','allergy_ok','housing_need']
    df_encoded, encoders = encode_features_for_clustering(df, cols_to_encode)

    feature_order = ['kids_ok','cost','type','allergy_ok','housing_need']
    X = df_encoded[feature_order].values
    K_candidates, WCSS = choose_optimal_k(X, k_min=2, k_max=min(6, max(2, len(X))))
    optimal_k = 3 if len(X) >= 6 else 2

    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    df_encoded['cluster'] = labels
    df['cluster'] = labels

    silhouette = None
    db_index = None
    try:
        if optimal_k > 1 and len(X) >= optimal_k:
            silhouette = round(float(silhouette_score(X, labels)), 2)
            db_index = round(float(davies_bouldin_score(X, labels)), 2)
    except Exception as e:
        app.logger.debug("Clustering metrics computation failed: %s", e)

    input_enc = {}
    for col, raw in zip(cols_to_encode, [kids_ok, pet_type, allergy_ok, housing_need]):
        le = encoders[col]
        raw_s = str(raw).strip()
        if raw_s in list(le.classes_):
            input_enc[col] = int(le.transform([raw_s])[0])
        else:
            input_enc[col] = 0

    input_enc['cost'] = float(cost)
    input_df = pd.DataFrame([input_enc])[feature_order]
    try:
        input_cluster = int(kmeans.predict(input_df)[0])
    except Exception:
        input_cluster = int(0)

    cluster_df = df[df['cluster'] == input_cluster]
    if not cluster_df.empty:
        cluster_pet_counts = cluster_df['pet'].value_counts()
        cluster_suggested = str(cluster_pet_counts.index[0])
        suggested_time = cluster_df[cluster_df['pet'] == cluster_suggested]['care_time'].mean()
        suggested_time = round(float(suggested_time), 2) if not pd.isna(suggested_time) else "N/A"
    else:
        cluster_suggested = "N/A"
        suggested_time = "N/A"

    cluster_members = []
    for _, row in cluster_df[['pet','care_time']].iterrows():
        cluster_members.append({
            "pet": str(row['pet']),
            "care_time": float(row['care_time'])
        })

    prolog_pet, prolog_time = get_prolog_prediction_by_trying_signatures(
        cost=cost,
        kids_ok=kids_ok,
        allergy_ok=allergy_ok,
        pet_type=pet_type,
        housing_need=housing_need
    )

    mismatch = (prolog_pet != cluster_suggested)
    elbow_plot = create_elbow_plot(K_candidates, WCSS)
    cluster_plot = create_cluster_pca_plot(X, df_encoded, kmeans, input_cluster)

    return {
        "Prolog_Suggested": prolog_pet,
        "Prolog_Time": prolog_time,
        "Cluster_Suggested": cluster_suggested,
        "Cluster_Time": suggested_time,
        "Cluster_Members": cluster_members,
        "All_Clusters_Detailed": df.groupby('cluster')['pet'].apply(lambda s: s.tolist()).to_dict(),
        "Cluster_Statistics": {int(c): {
            "total_pets": int(len(df[df['cluster'] == c])),
            "avg_time": float(df[df['cluster'] == c]['care_time'].mean()) if len(df[df['cluster'] == c])>0 else "N/A",
            "min_time": float(df[df['cluster'] == c]['care_time'].min()) if len(df[df['cluster'] == c])>0 else "N/A",
            "max_time": float(df[df['cluster'] == c]['care_time'].max()) if len(df[df['cluster'] == c])>0 else "N/A"
        } for c in sorted(df['cluster'].unique())},
        "Mismatch": mismatch,
        "Silhouette_Score": silhouette,
        "Davies_Bouldin_Index": db_index,
        "Input_Cluster": int(input_cluster),
        "Total_Clusters": int(optimal_k),
        "Total_Pets": int(len(df)),
        "Elbow_Plot": elbow_plot,
        "WCSS_Values": WCSS,
        "K_Values": K_candidates,
        "Cluster_Plot": cluster_plot
    }

@app.route("/")
def home():
    return redirect(url_for("clustering_form"))

@app.route("/clustering_form", methods=["GET"])
def clustering_form():
    return render_template("clustering_form.html")

@app.route("/clustering_predict", methods=["POST"])
def clustering_predict_route():
    try:
        kids_ok = request.form.get("kids_ok", "yes").strip()
        cost_raw = request.form.get("cost", "3000")
        try:
            cost = int(cost_raw)
        except Exception:
            cost = 3000
        pet_type = request.form.get("type", "mammal").strip()
        allergy_ok = request.form.get("allergy_ok", "no").strip()
        housing_need = request.form.get("housing_need", "none").strip()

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
        app.logger.exception("Clustering endpoint failed")
        return f"Clustering failed: {e}", 500

@app.route("/debug_prolog", methods=["GET"])
def debug_prolog():
    """
    Debug helper route to inspect pet(...) facts visible to pyswip.
    Returns a small JSON payload with count and sample.
    """
    try:
        rows = list(prolog.query("pet(Pet, _, KidsOk, Cost, Type, AllergyOk, Need)."))
        sample = []
        for r in rows[:20]:
            sample.append({k: str(v) for k, v in r.items()})
        return jsonify({"count": len(rows), "sample": sample})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/download_uploaded_app", methods=["GET"])
def download_uploaded_app():

    if os.path.exists(UPLOADED_APP_PATH):
        try:
            return send_file(UPLOADED_APP_PATH)
        except Exception as e:
            app.logger.warning("Could not send uploaded file: %s", e)
            return jsonify({"uploaded_path": UPLOADED_APP_PATH})
    else:
        return jsonify({"uploaded_path": UPLOADED_APP_PATH})

# ---------------------------
# Run
# ---------------------------
if __name__ == "__main__":
    # quick sanity log: show whether Prolog returned some pet facts
    try:
        sample = list(prolog.query("pet(P,_,K,C,T,A,N).", maxresult=1))
        app.logger.info("Prolog pet sample (1): %s", sample)
    except Exception as e:
        app.logger.debug("Prolog sample query failed: %s", e)

    app.run(debug=True, port=5000)
