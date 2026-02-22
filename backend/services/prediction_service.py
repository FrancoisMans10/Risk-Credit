import numpy as np
import pandas as pd


class PredictionService:
    """Service de prédiction d'éligibilité au crédit"""

    def predict(self, client_data: dict, gmm_0, gmm_1, scaler) -> dict:
        """Effectue une prédiction pour un nouveau client via le GMM"""
        input_df = pd.DataFrame(
            {
                "Age": [client_data["age"]],
                "Experience": [client_data["experience"]],
                "Income": [client_data["income"]],
                "Family": [client_data["family"]],
                "CCAvg": [client_data["ccavg"]],
                "Education": [client_data["education"]],
                "Mortgage": [client_data["mortgage"]],
                "Securities Account": [client_data["securities_account"]],
                "CD Account": [client_data["cd_account"]],
                "Online": [client_data["online"]],
                "CreditCard": [client_data["creditcard"]],
            }
        )

        input_scaled = scaler.transform(input_df)

        # Log-vraisemblances
        log_ll_0 = gmm_0.score_samples(input_scaled)
        log_ll_1 = gmm_1.score_samples(input_scaled)

        ll_0 = np.exp(log_ll_0)
        ll_1 = np.exp(log_ll_1)
        total = ll_0 + ll_1

        prob_accept = float(ll_1 / total)
        prob_reject = float(ll_0 / total)
        prediction = 1 if prob_accept > 0.5 else 0
        likelihood_ratio = float(ll_1 / (ll_0 + 1e-10))

        # Contributions par composante
        comp_contrib_0 = self._component_contributions(gmm_0, input_scaled)
        comp_contrib_1 = self._component_contributions(gmm_1, input_scaled)

        return {
            "prediction": prediction,
            "prediction_label": "CRÉDIT ACCORDÉ" if prediction == 1 else "CRÉDIT REFUSÉ",
            "prob_acceptance": round(prob_accept, 4),
            "prob_rejection": round(prob_reject, 4),
            "log_likelihood_0": round(float(log_ll_0[0]), 2),
            "log_likelihood_1": round(float(log_ll_1[0]), 2),
            "likelihood_ratio": round(likelihood_ratio, 3),
            "components": {
                "class_0": {
                    "weights": gmm_0.weights_.tolist(),
                    "contributions": comp_contrib_0,
                },
                "class_1": {
                    "weights": gmm_1.weights_.tolist(),
                    "contributions": comp_contrib_1,
                },
            },
        }

    # -- HELPERS ------------------------------------------------------------

    @staticmethod
    def _component_contributions(gmm, input_scaled) -> list:
        """Calcule la contribution de chaque composante pour l'échantillon"""
        contributions = []
        for i in range(gmm.n_components):
            weight = gmm.weights_[i]
            mean = gmm.means_[i]
            cov = gmm.covariances_[i]

            diff = input_scaled - mean
            reg_cov = cov + np.eye(cov.shape[0]) * 1e-6
            inv_cov = np.linalg.inv(reg_cov)
            exponent = -0.5 * np.sum(diff @ inv_cov * diff, axis=1)
            norm_factor = 1 / np.sqrt(
                (2 * np.pi) ** len(mean) * np.linalg.det(reg_cov)
            )
            component_likelihood = weight * norm_factor * np.exp(exponent)
            contributions.append(float(component_likelihood[0]))

        total = sum(contributions)
        if total > 0:
            contributions = [c / total for c in contributions]
        return [round(c, 4) for c in contributions]
