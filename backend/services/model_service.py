import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    classification_report, confusion_matrix,
)
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier


class ModelService:
    """Service d'entraînement et de comparaison de modèles"""

    # -- GMM ----------------------------------------------------------------

    def train_gmm(self, X_train, y_train, X_test, y_test) -> dict:
        """Entraîne le modèle GMM (un par classe) et retourne les résultats"""
        X_class_0 = X_train[y_train == 0]
        X_class_1 = X_train[y_train == 1]

        gmm_0 = GaussianMixture(
            n_components=3, covariance_type="full", random_state=42, max_iter=100
        )
        gmm_0.fit(X_class_0)

        gmm_1 = GaussianMixture(
            n_components=3, covariance_type="full", random_state=42, max_iter=100
        )
        gmm_1.fit(X_class_1)

        log_ll_0 = gmm_0.score_samples(X_test)
        log_ll_1 = gmm_1.score_samples(X_test)

        y_pred = (log_ll_1 > log_ll_0).astype(int)
        ll_0 = np.exp(log_ll_0)
        ll_1 = np.exp(log_ll_1)
        y_prob = ll_1 / (ll_0 + ll_1)

        y_test_arr = np.array(y_test)

        # Métriques
        metrics = {
            "accuracy": round(float(accuracy_score(y_test_arr, y_pred)), 4),
            "precision": round(float(precision_score(y_test_arr, y_pred)), 4),
            "recall": round(float(recall_score(y_test_arr, y_pred)), 4),
            "f1": round(float(f1_score(y_test_arr, y_pred)), 4),
            "auc": round(float(roc_auc_score(y_test_arr, y_prob)), 4),
        }

        # Matrice de confusion
        cm = confusion_matrix(y_test_arr, y_pred)

        # Courbe ROC
        fpr, tpr, _ = roc_curve(y_test_arr, y_prob)

        # Rapport de classification
        report = classification_report(
            y_test_arr, y_pred,
            target_names=["Refus de Prêt", "Acceptation de Prêt"],
            output_dict=True,
        )

        return {
            "gmm_0": gmm_0,
            "gmm_1": gmm_1,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "metrics": metrics,
            "confusion_matrix": cm.tolist(),
            "roc_curve": {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
            },
            "classification_report": {
                k: {kk: round(float(vv), 4) for kk, vv in v.items()} if isinstance(v, dict) else round(float(v), 4)
                for k, v in report.items()
            },
        }

    def get_gmm_results(self, y_test, y_pred, y_prob) -> dict:
        """Retourne les résultats formatés du GMM"""
        y_test_arr = np.array(y_test)

        metrics = {
            "accuracy": round(float(accuracy_score(y_test_arr, y_pred)), 4),
            "precision": round(float(precision_score(y_test_arr, y_pred)), 4),
            "recall": round(float(recall_score(y_test_arr, y_pred)), 4),
            "f1": round(float(f1_score(y_test_arr, y_pred)), 4),
            "auc": round(float(roc_auc_score(y_test_arr, y_prob)), 4),
        }

        cm = confusion_matrix(y_test_arr, y_pred)
        fpr, tpr, _ = roc_curve(y_test_arr, y_prob)

        report = classification_report(
            y_test_arr, y_pred,
            target_names=["Refus de Prêt", "Acceptation de Prêt"],
            output_dict=True,
        )

        return {
            "metrics": metrics,
            "confusion_matrix": cm.tolist(),
            "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
            "classification_report": {
                k: {kk: round(float(vv), 4) for kk, vv in v.items()} if isinstance(v, dict) else round(float(v), 4)
                for k, v in report.items()
            },
        }

    # -- COMPARAISON --------------------------------------------------------

    def compare_models(
        self, X_train, y_train, X_test, y_test, y_pred_gmm, y_prob_gmm, selected_models
    ) -> dict:
        """Compare le GMM avec d'autres modèles"""
        y_test_arr = np.array(y_test)

        all_results = {
            "GMM": self._compute_metrics(y_test_arr, y_pred_gmm, y_prob_gmm),
        }

        model_map = {
            "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
            "SVM": SVC(kernel="rbf", probability=True, random_state=42),
            "Naive Bayes": GaussianNB(),
            "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=10),
        }

        for name in selected_models:
            if name not in model_map:
                continue
            model = model_map[name]
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = (
                model.predict_proba(X_test)[:, 1]
                if hasattr(model, "predict_proba")
                else y_pred.astype(float)
            )
            all_results[name] = self._compute_metrics(y_test_arr, y_pred, y_prob)

        # Classement
        comparison_table = sorted(
            [{"model": k, **v["metrics"]} for k, v in all_results.items()],
            key=lambda x: x["f1"],
            reverse=True,
        )
        for i, row in enumerate(comparison_table):
            row["rank"] = i + 1

        return {
            "table": comparison_table,
            "details": {
                name: {
                    "metrics": res["metrics"],
                    "confusion_matrix": res["confusion_matrix"],
                    "roc_curve": res["roc_curve"],
                }
                for name, res in all_results.items()
            },
        }

    # -- RAPPORT ------------------------------------------------------------

    def generate_report(self, comparison_results: dict, df: pd.DataFrame) -> dict:
        """Génère le rapport final"""
        table = comparison_results["table"]
        best = table[0]
        gmm_row = next(r for r in table if r["model"] == "GMM")
        gmm_rank = gmm_row["rank"]

        acceptance_rate = round(df["Personal Loan"].sum() / len(df) * 100, 1)

        return {
            "best_model": best,
            "gmm": gmm_row,
            "gmm_rank": gmm_rank,
            "total_models": len(table),
            "dataset": {
                "n_clients": int(len(df)),
                "acceptance_rate": acceptance_rate,
                "n_variables": int(df.shape[1]),
            },
            "table": table,
        }

    # -- HELPERS ------------------------------------------------------------

    def _compute_metrics(self, y_true, y_pred, y_prob) -> dict:
        cm = confusion_matrix(y_true, y_pred)
        fpr, tpr, _ = roc_curve(y_true, y_prob)

        return {
            "metrics": {
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "precision": round(float(precision_score(y_true, y_pred)), 4),
                "recall": round(float(recall_score(y_true, y_pred)), 4),
                "f1": round(float(f1_score(y_true, y_pred)), 4),
                "auc": round(float(roc_auc_score(y_true, y_prob)), 4),
            },
            "confusion_matrix": cm.tolist(),
            "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        }
