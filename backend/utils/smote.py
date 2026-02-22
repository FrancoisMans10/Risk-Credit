import numpy as np


def manual_smote(X, y, target_ratio=1.0, random_state=42):
    """Implémentation manuelle de SMOTE pour équilibrer les classes"""
    np.random.seed(random_state)
    class_0 = X[y == 0]
    class_1 = X[y == 1]
    n_majority = len(class_0)
    n_minority = len(class_1)
    n_synthetic = int(n_majority * target_ratio) - n_minority

    if n_synthetic <= 0:
        return X, y

    synthetic_samples = []
    for _ in range(n_synthetic):
        idx = np.random.choice(len(class_1), 2, replace=True)
        sample1 = class_1[idx[0]]
        sample2 = class_1[idx[1]]
        alpha = np.random.random()
        synthetic = alpha * sample1 + (1 - alpha) * sample2
        synthetic_samples.append(synthetic)

    X_resampled = np.vstack([X, np.array(synthetic_samples)])
    y_resampled = np.concatenate([y, np.ones(n_synthetic)])

    return X_resampled, y_resampled
