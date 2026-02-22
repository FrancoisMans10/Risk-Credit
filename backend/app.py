# ============================================================================
# BACKEND FLASK API - ANALYSE DE PRÊTS BANCAIRES AVEC GMM
# Projet: Machine Learning en Finance
# Auteur: FRANCOIS MANSARE & MARCELLIN SOUKROUMDE
# ============================================================================

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from services.data_service import DataService
from services.model_service import ModelService
from services.prediction_service import PredictionService

# ============================================================================
# CONFIGURATION
# ============================================================================

app = Flask(__name__)
CORS(app)

# État global de l'application (en production, utiliser Redis/DB)
app_state = {
    "data_loaded": False,
    "preprocessing_done": False,
    "gmm_trained": False,
    "df": None,
    "X_train_balanced": None,
    "X_test_scaled": None,
    "y_train_balanced": None,
    "y_test": None,
    "scaler": None,
    "gmm_0": None,
    "gmm_1": None,
    "y_pred_gmm": None,
    "y_prob_gmm": None,
    "comparison_results": None,
}

data_service = DataService()
model_service = ModelService()
prediction_service = PredictionService()

# ============================================================================
# ROUTES - STATUS
# ============================================================================

@app.route("/api/status", methods=["GET"])
def get_status():
    """Retourne l'état actuel de l'application"""
    return jsonify({
        "data_loaded": app_state["data_loaded"],
        "preprocessing_done": app_state["preprocessing_done"],
        "gmm_trained": app_state["gmm_trained"],
        "rows": len(app_state["df"]) if app_state["df"] is not None else 0,
        "columns": app_state["df"].shape[1] if app_state["df"] is not None else 0,
    })

# ============================================================================
# ROUTES - DONNÉES
# ============================================================================

@app.route("/api/upload", methods=["POST"])
def upload_data():
    """Charge un fichier Excel"""
    try:
        if "file" not in request.files:
            return jsonify({"error": "Aucun fichier fourni"}), 400

        file = request.files["file"]
        filename = file.filename.lower()

        if filename.endswith(".csv"):
            df = pd.read_csv(file)
        else:
            # Try sheet "Data" first, fall back to first sheet
            try:
                df = pd.read_excel(file, sheet_name="Data")
            except ValueError:
                file.seek(0)
                df = pd.read_excel(file, sheet_name=0)

        app_state["df"] = df
        app_state["data_loaded"] = True

        return jsonify({
            "message": "Données chargées avec succès",
            "rows": len(df),
            "columns": df.shape[1],
            "column_names": df.columns.tolist(),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/data/exploration", methods=["GET"])
def get_data_exploration():
    """Retourne les données d'exploration"""
    if not app_state["data_loaded"]:
        return jsonify({"error": "Données non chargées"}), 400

    df = app_state["df"]
    result = data_service.get_exploration_data(df)
    return jsonify(result)

@app.route("/api/data/eda", methods=["GET"])
def get_eda():
    """Retourne les données d'analyse exploratoire"""
    if not app_state["data_loaded"]:
        return jsonify({"error": "Données non chargées"}), 400

    df = app_state["df"]
    result = data_service.get_eda_data(df)
    return jsonify(result)

# ============================================================================
# ROUTES - PRÉTRAITEMENT
# ============================================================================

@app.route("/api/preprocess", methods=["POST"])
def preprocess():
    """Lance le prétraitement des données"""
    if not app_state["data_loaded"]:
        return jsonify({"error": "Données non chargées"}), 400

    try:
        body = request.get_json() or {}
        use_smote = body.get("use_smote", True)

        df = app_state["df"]
        result = data_service.preprocess(df, use_smote=use_smote)

        app_state["X_train_balanced"] = result["X_train_balanced"]
        app_state["X_test_scaled"] = result["X_test_scaled"]
        app_state["y_train_balanced"] = result["y_train_balanced"]
        app_state["y_test"] = result["y_test"]
        app_state["scaler"] = result["scaler"]
        app_state["preprocessing_done"] = True

        return jsonify({
            "message": "Prétraitement terminé",
            "train_samples": len(result["X_train_balanced"]),
            "test_samples": len(result["X_test_scaled"]),
            "use_smote": use_smote,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ============================================================================
# ROUTES - GMM
# ============================================================================

@app.route("/api/train-gmm", methods=["POST"])
def train_gmm():
    """Entraîne le modèle GMM"""
    if not app_state["preprocessing_done"]:
        return jsonify({"error": "Prétraitement non effectué"}), 400

    try:
        result = model_service.train_gmm(
            app_state["X_train_balanced"],
            app_state["y_train_balanced"],
            app_state["X_test_scaled"],
            app_state["y_test"],
        )

        app_state["gmm_0"] = result["gmm_0"]
        app_state["gmm_1"] = result["gmm_1"]
        app_state["y_pred_gmm"] = result["y_pred"]
        app_state["y_prob_gmm"] = result["y_prob"]
        app_state["gmm_trained"] = True

        return jsonify({
            "message": "GMM entraîné avec succès",
            "metrics": result["metrics"],
            "confusion_matrix": result["confusion_matrix"],
            "roc_curve": result["roc_curve"],
            "classification_report": result["classification_report"],
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/gmm-results", methods=["GET"])
def get_gmm_results():
    """Retourne les résultats du GMM"""
    if not app_state["gmm_trained"]:
        return jsonify({"error": "GMM non entraîné"}), 400

    result = model_service.get_gmm_results(
        app_state["y_test"],
        app_state["y_pred_gmm"],
        app_state["y_prob_gmm"],
    )
    return jsonify(result)

# ============================================================================
# ROUTES - COMPARAISON
# ============================================================================

@app.route("/api/compare-models", methods=["POST"])
def compare_models():
    """Compare le GMM avec d'autres modèles"""
    if not app_state["gmm_trained"]:
        return jsonify({"error": "GMM non entraîné"}), 400

    try:
        body = request.get_json() or {}
        selected_models = body.get("models", [
            "Logistic Regression", "Random Forest",
            "Gradient Boosting", "SVM", "Naive Bayes", "Decision Tree"
        ])

        result = model_service.compare_models(
            app_state["X_train_balanced"],
            app_state["y_train_balanced"],
            app_state["X_test_scaled"],
            app_state["y_test"],
            app_state["y_pred_gmm"],
            app_state["y_prob_gmm"],
            selected_models,
        )

        app_state["comparison_results"] = result
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ============================================================================
# ROUTES - RAPPORT
# ============================================================================

@app.route("/api/report", methods=["GET"])
def get_report():
    """Retourne le rapport final"""
    if not app_state["gmm_trained"]:
        return jsonify({"error": "GMM non entraîné"}), 400
    if app_state["comparison_results"] is None:
        return jsonify({"error": "Comparaison non effectuée"}), 400

    df = app_state["df"]
    result = model_service.generate_report(
        app_state["comparison_results"],
        df,
    )
    return jsonify(result)

# ============================================================================
# ROUTES - PRÉDICTION
# ============================================================================

@app.route("/api/predict", methods=["POST"])
def predict():
    """Effectue une prédiction pour un nouveau client"""
    if not app_state["gmm_trained"]:
        return jsonify({"error": "GMM non entraîné"}), 400

    try:
        client_data = request.get_json()
        result = prediction_service.predict(
            client_data,
            app_state["gmm_0"],
            app_state["gmm_1"],
            app_state["scaler"],
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/gmm-info", methods=["GET"])
def get_gmm_info():
    """Retourne les informations sur les GMM entraînés"""
    if not app_state["gmm_trained"]:
        return jsonify({"error": "GMM non entraîné"}), 400

    return jsonify({
        "gmm_0": {
            "n_components": app_state["gmm_0"].n_components,
            "weights": app_state["gmm_0"].weights_.tolist(),
        },
        "gmm_1": {
            "n_components": app_state["gmm_1"].n_components,
            "weights": app_state["gmm_1"].weights_.tolist(),
        },
    })

# ============================================================================
# ROUTES - RESET
# ============================================================================

@app.route("/api/reset", methods=["POST"])
def reset():
    """Réinitialise l'état de l'application"""
    for key in app_state:
        if isinstance(app_state[key], bool):
            app_state[key] = False
        else:
            app_state[key] = None
    return jsonify({"message": "Application réinitialisée"})

# ============================================================================
# EXÉCUTION
# ============================================================================

if __name__ == "__main__":
    app.run(debug=True, port=5000)
