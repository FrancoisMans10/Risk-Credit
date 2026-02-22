import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from utils.smote import manual_smote


class DataService:
    """Service de gestion et prétraitement des données"""

    def get_exploration_data(self, df: pd.DataFrame) -> dict:
        """Retourne les données d'exploration du dataset"""
        target_counts = df["Personal Loan"].value_counts()
        acceptance_rate = (df["Personal Loan"].sum() / len(df)) * 100

        return {
            "summary": {
                "n_clients": int(len(df)),
                "n_variables": int(df.shape[1]),
                "missing_values": int(df.isnull().sum().sum()),
                "acceptance_rate": round(acceptance_rate, 1),
            },
            "target_distribution": {
                "labels": ["Refus (0)", "Acceptation (1)"],
                "values": [int(target_counts.get(0, 0)), int(target_counts.get(1, 0))],
                "percentages": [
                    round(target_counts.get(0, 0) / len(df) * 100, 1),
                    round(target_counts.get(1, 0) / len(df) * 100, 1),
                ],
            },
            "preview": df.head(20).to_dict(orient="records"),
            "columns": df.columns.tolist(),
            "descriptive_stats": df.describe().round(2).reset_index().to_dict(orient="records"),
        }

    def get_eda_data(self, df: pd.DataFrame) -> dict:
        """Retourne les données pour l'analyse exploratoire"""
        # Corrélations avec la variable cible
        correlations = df.corr()["Personal Loan"].sort_values(ascending=False)
        corr_data = [
            {"variable": var, "correlation": round(float(val), 4)}
            for var, val in correlations[1:].items()
        ]

        # Matrice de corrélation complète
        corr_matrix = df.corr().round(2)
        corr_matrix_data = {
            "labels": corr_matrix.columns.tolist(),
            "values": corr_matrix.values.tolist(),
        }

        # Boxplot data
        boxplot_data = {}
        for col in ["Income", "CCAvg", "Age"]:
            for loan_val in [0, 1]:
                subset = df[df["Personal Loan"] == loan_val][col]
                boxplot_data[f"{col}_{loan_val}"] = {
                    "min": float(subset.min()),
                    "q1": float(subset.quantile(0.25)),
                    "median": float(subset.median()),
                    "q3": float(subset.quantile(0.75)),
                    "max": float(subset.max()),
                    "mean": round(float(subset.mean()), 2),
                }

        # Distribution catégorielle
        cat_distributions = {}
        for col in ["Education", "Family", "CD Account"]:
            ct = pd.crosstab(df[col], df["Personal Loan"])
            cat_distributions[col] = {
                "labels": [str(x) for x in ct.index.tolist()],
                "refus": ct[0].tolist(),
                "acceptation": ct[1].tolist(),
            }

        return {
            "correlations": corr_data,
            "correlation_matrix": corr_matrix_data,
            "boxplot_data": boxplot_data,
            "categorical_distributions": cat_distributions,
        }

    def preprocess(self, df: pd.DataFrame, use_smote: bool = True) -> dict:
        """Prétraite les données pour l'entraînement"""
        X = df.drop(["ID", "ZIP Code", "Personal Loan"], axis=1)
        y = df["Personal Loan"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        if use_smote:
            X_train_balanced, y_train_balanced = manual_smote(
                X_train_scaled, y_train.values, target_ratio=1.0, random_state=42
            )
        else:
            X_train_balanced = X_train_scaled
            y_train_balanced = y_train.values

        return {
            "X_train_balanced": X_train_balanced,
            "X_test_scaled": X_test_scaled,
            "y_train_balanced": y_train_balanced,
            "y_test": y_test,
            "scaler": scaler,
        }
