import marimo

__generated_with = "0.24.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import warnings
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (
        accuracy_score, balanced_accuracy_score, precision_score, recall_score,
        f1_score, confusion_matrix, roc_curve, precision_recall_curve,
        roc_auc_score, average_precision_score
    )
    from sklearn.svm import SVC

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    RANDOM_STATE = 42
    np.random.seed(RANDOM_STATE)
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.22

    # ----------------------------------------------------------------------
    # 1. Загрузка и подготовка California Housing
    # ----------------------------------------------------------------------
    from sklearn.datasets import fetch_california_housing

    DATASET_TITLE = "California Housing"
    TARGET_DESCRIPTION = (
        "класс 1 — медианная стоимость жилья в районе выше 250 000 долларов "
        "(MedHouseVal > 2.5); класс 0 — не выше 250 000 долларов"
    )
    SOURCE_SIZE = 20_640
    EXPERIMENT_SIZE = 12_000
    MODEL_TRAIN_CAP = 3_000
    NYSTROEM_COMPONENTS = 160
    KLR_LR = 0.02
    KLR_MAX_ITER = 220
    OUTPUT_FOLDER = "lab6_housing_results"

    housing = fetch_california_housing(as_frame=True)
    housing_df = housing.frame.copy()
    y_full = (housing_df["MedHouseVal"].to_numpy(dtype=float) > 2.5).astype(int)
    X_frame = housing_df.drop(columns=["MedHouseVal"])
    feature_names = X_frame.columns.tolist()
    X_full = X_frame.to_numpy(dtype=float)

    # Стратифицированный экспериментальный срез. Общий датасет содержит 20 640 записей.
    if len(y_full) > EXPERIMENT_SIZE:
        keep_idx, _ = train_test_split(
            np.arange(len(y_full)), train_size=EXPERIMENT_SIZE,
            random_state=RANDOM_STATE, stratify=y_full
        )
        X_all, y_all = X_full[keep_idx], y_full[keep_idx]
    else:
        X_all, y_all = X_full, y_full

    # Базовые проверки до обучения.
    X_all = np.asarray(X_all, dtype=float)
    y_all = np.asarray(y_all, dtype=int).reshape(-1)
    if X_all.shape[0] < 10_000:
        raise ValueError("Для лабораторной требуется не менее 10 000 объектов в экспериментальной выборке")
    if not np.isfinite(X_all).all():
        raise ValueError("В признаках после обработки остались NaN или бесконечные значения")
    if np.unique(y_all).size != 2:
        raise ValueError("После подготовки должны остаться ровно два класса")

    # Разбиение: 60% train, 20% validation, 20% test.
    X_train_raw, X_tmp, y_train, y_tmp = train_test_split(
        X_all, y_all, test_size=0.40, random_state=RANDOM_STATE, stratify=y_all
    )
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_tmp
    )

    # ВАЖНО: scaler fit только на train, без утечки информации из validation/test.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)
    X_test = scaler.transform(X_test_raw)

    # Обучающие kernel-алгоритмы получают одну общую стратифицированную подвыборку.
    if len(y_train) > MODEL_TRAIN_CAP:
        fit_idx, _ = train_test_split(
            np.arange(len(y_train)), train_size=MODEL_TRAIN_CAP,
            random_state=RANDOM_STATE, stratify=y_train
        )
    else:
        fit_idx = np.arange(len(y_train))
    X_fit = X_train_scaled[fit_idx]
    y_fit = y_train[fit_idx]
    X_val = np.asarray(X_val, dtype=float)
    X_test = np.asarray(X_test, dtype=float)

    class_distribution = pd.DataFrame({
        "Класс": [0, 1],
        "Описание": ["Отрицательный класс", "Положительный класс"],
        "Количество": [int(np.sum(y_all == 0)), int(np.sum(y_all == 1))],
        "Доля": [float(np.mean(y_all == 0)), float(np.mean(y_all == 1))],
    })
    print(f"Датасет: {DATASET_TITLE}")
    print(f"Исходный размер: {SOURCE_SIZE:,}; экспериментальный размер: {len(y_all):,}")
    print(f"Train={len(y_train):,}; validation={len(y_val):,}; test={len(y_test):,}; признаков={X_all.shape[1]}")
    print(f"Kernel train subset={len(y_fit):,}; доля положительного класса={np.mean(y_all == 1):.3f}")


    # ----------------------------------------------------------------------
    # 2. Общие функции: ядра, расстояния, пороги и метрики
    # ----------------------------------------------------------------------
    def sigmoid(z):
        z = np.clip(np.asarray(z, dtype=float), -35.0, 35.0)
        return 1.0 / (1.0 + np.exp(-z))


    def kernel_matrix(A, B, spec):
        """Матрица K(A,B) для линейного, полиномиального и RBF-ядер."""
        kind = spec["kind"]
        dot = A @ B.T
        if kind == "linear":
            return dot
        if kind == "poly":
            gamma = float(spec.get("gamma", 1.0 / A.shape[1]))
            coef0 = float(spec.get("coef0", 1.0))
            degree = int(spec.get("degree", 2))
            return (gamma * dot + coef0) ** degree
        if kind == "rbf":
            gamma = float(spec["gamma"])
            a2 = np.sum(A * A, axis=1)[:, None]
            b2 = np.sum(B * B, axis=1)[None, :]
            d2 = np.maximum(a2 + b2 - 2.0 * dot, 0.0)
            return np.exp(-gamma * d2)
        raise ValueError(f"Неизвестный тип ядра: {kind}")


    def kernel_diag(A, spec):
        kind = spec["kind"]
        norm2 = np.sum(A * A, axis=1)
        if kind == "linear":
            return norm2
        if kind == "poly":
            gamma = float(spec.get("gamma", 1.0 / A.shape[1]))
            coef0 = float(spec.get("coef0", 1.0))
            degree = int(spec.get("degree", 2))
            return (gamma * norm2 + coef0) ** degree
        if kind == "rbf":
            return np.ones(A.shape[0], dtype=float)
        raise ValueError(f"Неизвестный тип ядра: {kind}")


    def kernel_distance_matrix(A, B, spec):
        """rho_K(x,z)=sqrt(K(x,x)+K(z,z)-2K(x,z))."""
        cross = kernel_matrix(A, B, spec)
        d2 = kernel_diag(A, spec)[:, None] + kernel_diag(B, spec)[None, :] - 2.0 * cross
        return np.sqrt(np.maximum(d2, 0.0))


    def choose_threshold_by_f1(y_true, scores):
        """Порог выбирается только по validation; test здесь никогда не передаётся."""
        scores = np.asarray(scores, dtype=float)
        quantiles = np.linspace(0.01, 0.99, 99)
        candidates = np.unique(np.quantile(scores, quantiles))
        if candidates.size == 0:
            return 0.5, 0.0
        best_threshold = float(candidates[0])
        best_f1 = -1.0
        for threshold in candidates:
            pred = (scores >= threshold).astype(int)
            current = f1_score(y_true, pred, zero_division=0)
            if current > best_f1:
                best_f1 = float(current)
                best_threshold = float(threshold)
        return best_threshold, best_f1


    def evaluate_scores(y_true, scores, threshold):
        scores = np.asarray(scores, dtype=float)
        pred = (scores >= threshold).astype(int)
        return {
            "Threshold": float(threshold),
            "Accuracy": float(accuracy_score(y_true, pred)),
            "Balanced accuracy": float(balanced_accuracy_score(y_true, pred)),
            "Precision": float(precision_score(y_true, pred, zero_division=0)),
            "Recall": float(recall_score(y_true, pred, zero_division=0)),
            "F1": float(f1_score(y_true, pred, zero_division=0)),
            "ROC-AUC": float(roc_auc_score(y_true, scores)),
            "AP": float(average_precision_score(y_true, scores)),
            "Confusion matrix": confusion_matrix(y_true, pred, labels=[0, 1]),
        }


    def dataframe_html(frame, digits=4):
        return mo.Html(frame.to_html(
            index=False, border=0, classes="dataframe",
            float_format=lambda x: f"{x:.{digits}f}"
        ))


    # ----------------------------------------------------------------------
    # 3. Собственная реализация Kernel-kNN
    # ----------------------------------------------------------------------
    class KernelKNN:
        def __init__(self, n_neighbors=7, kernel_spec=None, weights="distance"):
            if n_neighbors < 1:
                raise ValueError("n_neighbors должен быть положительным")
            self.n_neighbors = int(n_neighbors)
            self.kernel_spec = kernel_spec or {"kind": "rbf", "gamma": 0.1}
            self.weights = weights

        def fit(self, X, y):
            self.X_ = np.asarray(X, dtype=float)
            self.y_ = np.asarray(y, dtype=int)
            if self.X_.shape[0] != self.y_.shape[0]:
                raise ValueError("X и y должны содержать одинаковое число объектов")
            return self

        def score_from_distance_matrix(self, distances, k=None):
            k = min(int(k or self.n_neighbors), self.X_.shape[0])
            # argpartition быстрее полной сортировки для выбора k ближайших.
            indices = np.argpartition(distances, kth=k - 1, axis=1)[:, :k]
            d_selected = np.take_along_axis(distances, indices, axis=1)
            order = np.argsort(d_selected, axis=1)
            indices = np.take_along_axis(indices, order, axis=1)
            d_selected = np.take_along_axis(d_selected, order, axis=1)
            labels = self.y_[indices]
            if self.weights == "distance":
                weights = 1.0 / np.maximum(d_selected, 1e-9)
            elif self.weights == "uniform":
                weights = np.ones_like(d_selected)
            else:
                raise ValueError("weights должен быть 'uniform' или 'distance'")
            return np.sum(weights * labels, axis=1) / np.maximum(np.sum(weights, axis=1), 1e-12)

        def predict_score(self, X):
            D = kernel_distance_matrix(np.asarray(X, dtype=float), self.X_, self.kernel_spec)
            return self.score_from_distance_matrix(D)

        def predict(self, X, threshold=0.0):
            return (self.predict_score(X) >= threshold).astype(int)


    # ----------------------------------------------------------------------
    # 4. Ядерная логистическая регрессия: Nyström + L2 + RMSProp
    # ----------------------------------------------------------------------
    class NystroemMap:
        """Приближённое отображение Phi(X)=K(X,L)K(L,L)^(-1/2)."""
        def __init__(self, kernel_spec, n_components=160, random_state=42):
            self.kernel_spec = dict(kernel_spec)
            self.n_components = int(n_components)
            self.random_state = int(random_state)

        def fit(self, X):
            X = np.asarray(X, dtype=float)
            if self.kernel_spec["kind"] == "linear":
                self.is_linear_ = True
                self.landmarks_ = None
                self.normalizer_ = None
                return self
            self.is_linear_ = False
            rng = np.random.default_rng(self.random_state)
            m = min(self.n_components, X.shape[0])
            landmark_idx = rng.choice(X.shape[0], size=m, replace=False)
            self.landmarks_ = X[landmark_idx].copy()
            W = kernel_matrix(self.landmarks_, self.landmarks_, self.kernel_spec)
            W = 0.5 * (W + W.T)
            eigenvalues, eigenvectors = np.linalg.eigh(W)
            floor = max(float(np.max(eigenvalues)) * 1e-8, 1e-10)
            eigenvalues = np.maximum(eigenvalues, floor)
            self.normalizer_ = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
            return self

        def transform(self, X):
            X = np.asarray(X, dtype=float)
            if self.is_linear_:
                return X
            return kernel_matrix(X, self.landmarks_, self.kernel_spec) @ self.normalizer_


    class KernelLogisticRegressionL2:
        """Логистическая регрессия в ядерном пространстве с L2-штрафом."""
        def __init__(self, kernel_spec, l2=0.01, n_components=160,
                     lr=0.01, max_iter=250, beta=0.9, random_state=42):
            self.kernel_spec = dict(kernel_spec)
            self.l2 = float(l2)
            self.n_components = int(n_components)
            self.lr = float(lr)
            self.max_iter = int(max_iter)
            self.beta = float(beta)
            self.random_state = int(random_state)

        def fit(self, X, y):
            X = np.asarray(X, dtype=float)
            y = np.asarray(y, dtype=int)
            self.mapper_ = NystroemMap(
                self.kernel_spec, self.n_components, self.random_state
            ).fit(X)
            Z = self.mapper_.transform(X)
            n, d = Z.shape
            self.coef_ = np.zeros(d, dtype=float)
            self.intercept_ = 0.0
            avg_sq = np.zeros(d, dtype=float)
            avg_sq_intercept = 0.0
            # Балансировка весами объектов, рассчитанная только по train.
            n_pos = max(int(np.sum(y == 1)), 1)
            n_neg = max(int(np.sum(y == 0)), 1)
            sample_weights = np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))
            sample_weights = sample_weights / np.mean(sample_weights)
            self.history_ = {"loss": [], "grad_norm": []}

            for iteration in range(self.max_iter):
                logits = Z @ self.coef_ + self.intercept_
                probabilities = sigmoid(logits)
                residual = sample_weights * (probabilities - y) / np.sum(sample_weights)
                grad_coef = Z.T @ residual + self.l2 * self.coef_
                grad_intercept = float(np.sum(residual))
                objective = float(
                    np.sum(sample_weights * (np.logaddexp(0.0, logits) - y * logits))
                    / np.sum(sample_weights)
                    + 0.5 * self.l2 * np.dot(self.coef_, self.coef_)
                )
                grad_norm = float(np.sqrt(np.dot(grad_coef, grad_coef) + grad_intercept**2))
                self.history_["loss"].append(objective)
                self.history_["grad_norm"].append(grad_norm)
                if not np.isfinite(objective) or not np.isfinite(grad_norm):
                    raise FloatingPointError("KLR: обнаружено переполнение/NaN при оптимизации")
                if grad_norm < 1e-6:
                    break
                avg_sq = self.beta * avg_sq + (1.0 - self.beta) * (grad_coef ** 2)
                avg_sq_intercept = self.beta * avg_sq_intercept + (1.0 - self.beta) * grad_intercept**2
                self.coef_ -= self.lr * grad_coef / (np.sqrt(avg_sq) + 1e-8)
                self.intercept_ -= self.lr * grad_intercept / (np.sqrt(avg_sq_intercept) + 1e-8)
            return self

        def decision_function(self, X):
            return self.mapper_.transform(X) @ self.coef_ + self.intercept_

        def predict_proba(self, X):
            return sigmoid(self.decision_function(X))

        def predict(self, X, threshold=0.5):
            return (self.predict_proba(X) >= threshold).astype(int)


    def make_kernel_specs(n_features):
        base_gamma = 1.0 / max(int(n_features), 1)
        return [
            {"name": "Линейное", "kind": "linear"},
            {"name": "Полиномиальное d=2", "kind": "poly", "degree": 2,
             "gamma": base_gamma, "coef0": 1.0},
            {"name": f"RBF gamma={base_gamma:.4g}", "kind": "rbf", "gamma": base_gamma},
            {"name": f"RBF gamma={2*base_gamma:.4g}", "kind": "rbf", "gamma": 2.0 * base_gamma},
        ]


    def choose_best_by_ap(rows, model_key="model"):
        return sorted(rows, key=lambda row: (row["val_ap"], row["val_f1"]), reverse=True)[0]

    kernel_specs = make_kernel_specs(X_fit.shape[1])
    gamma_base = 1.0 / max(X_fit.shape[1], 1)

    # ----------------------------------------------------------------------
    # 5. Поиск гиперпараметров и итоговая оценка
    # ----------------------------------------------------------------------
    # Все параметры выбираются по validation. Test используется только после выбора.
    knn_rows = []
    best_knn_info = None
    best_knn_val_key = (-1.0, -1.0)

    for spec in kernel_specs:
        val_distances = kernel_distance_matrix(X_val, X_fit, spec)
        for k_value in [3, 5, 11, 21, 35]:
            for weight_mode in ["uniform", "distance"]:
                knn_model = KernelKNN(k_value, spec, weight_mode).fit(X_fit, y_fit)
                val_scores = knn_model.score_from_distance_matrix(val_distances, k_value)
                threshold, val_f1 = choose_threshold_by_f1(y_val, val_scores)
                val_ap = float(average_precision_score(y_val, val_scores))
                val_roc = float(roc_auc_score(y_val, val_scores))
                row = {
                    "kernel_spec": spec, "kernel_name": spec["name"],
                    "k": k_value, "weights": weight_mode,
                    "threshold": threshold, "val_f1": val_f1,
                    "val_ap": val_ap, "val_roc_auc": val_roc,
                }
                knn_rows.append(row)
                key = (val_ap, val_f1)
                if key > best_knn_val_key:
                    best_knn_val_key = key
                    best_knn_info = row.copy()

    knn_grid = pd.DataFrame([{
        "Ядро": r["kernel_name"], "k": r["k"], "Взвешивание": r["weights"],
        "Порог": r["threshold"], "Validation F1": r["val_f1"],
        "Validation AP": r["val_ap"], "Validation ROC-AUC": r["val_roc_auc"],
    } for r in knn_rows]).sort_values(
        ["Validation AP", "Validation F1"], ascending=False
    ).reset_index(drop=True)

    # После выбора параметров только теперь вычисляем test scores.
    best_knn_model = KernelKNN(
        best_knn_info["k"], best_knn_info["kernel_spec"], best_knn_info["weights"]
    ).fit(X_fit, y_fit)
    best_knn_test_scores = best_knn_model.predict_score(X_test)
    best_knn_threshold = best_knn_info["threshold"]

    # ---------------- Kernel Logistic Regression ----------------
    klr_rows = []
    best_klr_info = None
    best_klr_val_key = (-1.0, -1.0)
    for spec in kernel_specs:
        for l2_value in [1e-4, 1e-3, 1e-2, 1e-1]:
            klr_model = KernelLogisticRegressionL2(
                kernel_spec=spec, l2=l2_value, n_components=NYSTROEM_COMPONENTS,
                lr=KLR_LR, max_iter=KLR_MAX_ITER, random_state=RANDOM_STATE
            ).fit(X_fit, y_fit)
            val_scores = klr_model.predict_proba(X_val)
            threshold, val_f1 = choose_threshold_by_f1(y_val, val_scores)
            val_ap = float(average_precision_score(y_val, val_scores))
            val_roc = float(roc_auc_score(y_val, val_scores))
            row = {
                "kernel_spec": spec, "kernel_name": spec["name"], "l2": l2_value,
                "threshold": threshold, "val_f1": val_f1, "val_ap": val_ap,
                "val_roc_auc": val_roc, "iterations": len(klr_model.history_["loss"]),
            }
            klr_rows.append(row)
            key = (val_ap, val_f1)
            if key > best_klr_val_key:
                best_klr_val_key = key
                best_klr_info = row.copy()

    klr_grid = pd.DataFrame([{
        "Ядро": r["kernel_name"], "L2 lambda": r["l2"],
        "Порог": r["threshold"], "Validation F1": r["val_f1"],
        "Validation AP": r["val_ap"], "Validation ROC-AUC": r["val_roc_auc"],
        "Итераций": r["iterations"],
    } for r in klr_rows]).sort_values(
        ["Validation AP", "Validation F1"], ascending=False
    ).reset_index(drop=True)

    best_klr_model = KernelLogisticRegressionL2(
        kernel_spec=best_klr_info["kernel_spec"], l2=best_klr_info["l2"],
        n_components=NYSTROEM_COMPONENTS, lr=KLR_LR,
        max_iter=KLR_MAX_ITER, random_state=RANDOM_STATE
    ).fit(X_fit, y_fit)
    best_klr_test_scores = best_klr_model.predict_proba(X_test)
    best_klr_threshold = best_klr_info["threshold"]

    # ---------------- SVC: linear, polynomial, RBF ----------------
    svc_candidates = []
    for C_value in [0.1, 1.0, 10.0]:
        svc_candidates.append({"kernel": "linear", "C": C_value})
    for C_value in [0.1, 1.0, 10.0]:
        for degree_value in [2, 3]:
            svc_candidates.append({
                "kernel": "poly", "C": C_value, "degree": degree_value,
                "gamma": "scale", "coef0": 1.0,
            })
    for C_value in [0.1, 1.0, 10.0]:
        for gamma_value in ["scale", gamma_base]:
            svc_candidates.append({"kernel": "rbf", "C": C_value, "gamma": gamma_value})

    svc_rows = []
    best_svc_info = None
    best_svc_val_key = (-1.0, -1.0)
    for params in svc_candidates:
        svc_model = SVC(
            **params, class_weight="balanced",
            cache_size=1000, random_state=RANDOM_STATE
        )
        svc_model.fit(X_fit, y_fit)
        val_scores = svc_model.decision_function(X_val)
        threshold, val_f1 = choose_threshold_by_f1(y_val, val_scores)
        val_ap = float(average_precision_score(y_val, val_scores))
        val_roc = float(roc_auc_score(y_val, val_scores))
        params_text = ", ".join(f"{key}={value}" for key, value in params.items())
        row = {
            "params": params.copy(), "params_text": params_text,
            "threshold": threshold, "val_f1": val_f1, "val_ap": val_ap,
            "val_roc_auc": val_roc,
        }
        svc_rows.append(row)
        key = (val_ap, val_f1)
        if key > best_svc_val_key:
            best_svc_val_key = key
            best_svc_info = row.copy()

    svc_grid = pd.DataFrame([{
        "Параметры": r["params_text"], "Порог": r["threshold"],
        "Validation F1": r["val_f1"], "Validation AP": r["val_ap"],
        "Validation ROC-AUC": r["val_roc_auc"],
    } for r in svc_rows]).sort_values(
        ["Validation AP", "Validation F1"], ascending=False
    ).reset_index(drop=True)

    best_svc_model = SVC(
        **best_svc_info["params"], class_weight="balanced",
        cache_size=1000, random_state=RANDOM_STATE
    ).fit(X_fit, y_fit)
    best_svc_test_scores = best_svc_model.decision_function(X_test)
    best_svc_threshold = best_svc_info["threshold"]

    # ---------------- финальное сравнение на test ----------------
    model_results = [
        ("Kernel-kNN", best_knn_test_scores, best_knn_threshold,
         f"ядро={best_knn_info['kernel_name']}; k={best_knn_info['k']}; weights={best_knn_info['weights']}"),
        ("Kernel Logistic Regression", best_klr_test_scores, best_klr_threshold,
         f"ядро={best_klr_info['kernel_name']}; lambda={best_klr_info['l2']:g}; Nyström={NYSTROEM_COMPONENTS}"),
        ("SVC (scikit-learn)", best_svc_test_scores, best_svc_threshold,
         best_svc_info["params_text"]),
    ]
    comparison_rows = []
    confusion_matrices = {}
    for model_name, scores, threshold, params_text in model_results:
        metric_values = evaluate_scores(y_test, scores, threshold)
        confusion_matrices[model_name] = metric_values["Confusion matrix"]
        comparison_rows.append({
            "Модель": model_name, "Параметры": params_text,
            "Порог (validation)": metric_values["Threshold"],
            "Accuracy": metric_values["Accuracy"],
            "Balanced accuracy": metric_values["Balanced accuracy"],
            "Precision": metric_values["Precision"],
            "Recall": metric_values["Recall"],
            "F1": metric_values["F1"],
            "ROC-AUC": metric_values["ROC-AUC"],
            "AP": metric_values["AP"],
        })
    comparison = pd.DataFrame(comparison_rows).sort_values(
        ["AP", "F1"], ascending=False
    ).reset_index(drop=True)

    # ----------------------------------------------------------------------
    # 6. Сохранение результатов в CSV
    # ----------------------------------------------------------------------
    RESULT_DIR = Path.cwd() / OUTPUT_FOLDER
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    class_distribution.to_csv(RESULT_DIR / "class_distribution.csv", index=False, encoding="utf-8-sig")
    knn_grid.to_csv(RESULT_DIR / "knn_validation_grid.csv", index=False, encoding="utf-8-sig")
    klr_grid.to_csv(RESULT_DIR / "kernel_logistic_validation_grid.csv", index=False, encoding="utf-8-sig")
    svc_grid.to_csv(RESULT_DIR / "svc_validation_grid.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(RESULT_DIR / "test_comparison.csv", index=False, encoding="utf-8-sig")
    for model_name, cm in confusion_matrices.items():
        safe_name = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        pd.DataFrame(cm, index=["true_0", "true_1"], columns=["pred_0", "pred_1"]).to_csv(
            RESULT_DIR / f"confusion_{safe_name}.csv", encoding="utf-8-sig"
        )

    # ----------------------------------------------------------------------
    # 7. Визуализация результатов
    # ----------------------------------------------------------------------
    fig_classes, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Класс 0", "Класс 1"], [int(np.sum(y_all == 0)), int(np.sum(y_all == 1))])
    ax.set_title("Распределение классов в экспериментальной выборке")
    ax.set_ylabel("Количество объектов")
    fig_classes.tight_layout()

    fig_grids, grid_axes = plt.subplots(1, 3, figsize=(16, 4.5))
    grid_axes[0].bar(np.arange(min(12, len(knn_grid))), knn_grid["Validation AP"].head(12))
    grid_axes[0].set_title("Kernel-kNN: лучшие конфигурации")
    grid_axes[0].set_ylabel("Validation AP")
    grid_axes[0].tick_params(axis="x", labelrotation=70)
    grid_axes[1].bar(np.arange(min(12, len(klr_grid))), klr_grid["Validation AP"].head(12))
    grid_axes[1].set_title("Kernel Logistic: лучшие конфигурации")
    grid_axes[1].tick_params(axis="x", labelrotation=70)
    grid_axes[2].bar(np.arange(min(12, len(svc_grid))), svc_grid["Validation AP"].head(12))
    grid_axes[2].set_title("SVC: лучшие конфигурации")
    grid_axes[2].tick_params(axis="x", labelrotation=70)
    fig_grids.tight_layout()

    fig_cm, cm_axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (model_name, cm) in zip(cm_axes, confusion_matrices.items()):
        ax.imshow(cm, cmap="Blues")
        ax.set_title(model_name)
        ax.set_xlabel("Предсказанный класс")
        ax.set_ylabel("Истинный класс")
        ax.set_xticks([0, 1], labels=["0", "1"])
        ax.set_yticks([0, 1], labels=["0", "1"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig_cm.tight_layout()

    fig_curves, curve_axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for model_name, scores, threshold, _params in model_results:
        fpr, tpr, _ = roc_curve(y_test, scores)
        precision, recall, _ = precision_recall_curve(y_test, scores)
        metric_row = comparison.loc[comparison["Модель"] == model_name].iloc[0]
        curve_axes[0].plot(fpr, tpr, label=f"{model_name} (AUC={metric_row['ROC-AUC']:.3f})")
        curve_axes[1].step(recall, precision, where="post", label=f"{model_name} (AP={metric_row['AP']:.3f})")
    curve_axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    curve_axes[0].set_title("ROC-кривые на test")
    curve_axes[0].set_xlabel("False Positive Rate")
    curve_axes[0].set_ylabel("True Positive Rate")
    curve_axes[1].set_title("PR-кривые на test")
    curve_axes[1].set_xlabel("Recall")
    curve_axes[1].set_ylabel("Precision")
    for ax in curve_axes:
        ax.legend()
        ax.grid(alpha=0.25)
    fig_curves.tight_layout()

    # ----------------------------------------------------------------------
    # 8. Динамически формируемый отчёт Marimo
    # ----------------------------------------------------------------------
    knn_best_text = (
        f"ядро={best_knn_info['kernel_name']}, k={best_knn_info['k']}, "
        f"взвешивание={best_knn_info['weights']}"
    )
    klr_best_text = (
        f"ядро={best_klr_info['kernel_name']}, lambda={best_klr_info['l2']:g}, "
        f"число компонент Нистрема={NYSTROEM_COMPONENTS}"
    )
    svc_best_text = best_svc_info["params_text"]
    best_test = comparison.iloc[0]
    report = mo.vstack([
        mo.md(f"""
    # Лабораторная работа №6. Ядерные методы классификации

    **Датасет:** {DATASET_TITLE}.  
    **Постановка:** {TARGET_DESCRIPTION}.  
    **Исходный размер:** {SOURCE_SIZE:,} объектов.  
    **Экспериментальная стратифицированная выборка:** {len(y_all):,} объектов.  
    **Число признаков после предобработки:** {X_all.shape[1]}.  
    **Разбиение:** train={len(y_train):,}, validation={len(y_val):,}, test={len(y_test):,}.  
    **Обучающая подвыборка ядерных алгоритмов:** {len(X_fit):,} объектов.

    Масштабирование StandardScaler обучено только на train. Параметры и пороги выбирались по validation; test использовался только для финальной оценки. Ограничение объёма обучающей подвыборки связано с квадратичной сложностью ядерных вычислений.
    """),
        mo.md("## 2.1. Подготовка набора данных"),
        dataframe_html(class_distribution),
        fig_classes,
        mo.md(r"""
    ## 2.2. Реализация метода ближайших соседей (Kernel-kNN)

    Реализован собственный метод k ближайших соседей. Расстояние между объектами вычисляется через ядро:

    \[\rho_K(x,z)=\sqrt{K(x,x)+K(z,z)-2K(x,z)}.\]

    Рассматривались линейное, полиномиальное и RBF-ядра. Проверялись значения \(k\in\{3,5,11,21,35\}\) и два варианта голосования: равные веса и веса, обратно пропорциональные расстоянию. Конфигурация выбиралась по AP на validation, а порог — по F1 на validation.
    """),
        dataframe_html(knn_grid.head(12)),
        mo.md(f"**Лучшая конфигурация Kernel-kNN:** {knn_best_text}. Validation AP={best_knn_info['val_ap']:.4f}, F1={best_knn_info['val_f1']:.4f}."),
        mo.md(r"""
    ## 2.3. Ядерная логистическая регрессия с L2-регуляризацией

    Реализована модель с логистической функцией потерь и L2-штрафом:

    \[Q(\beta,b)=-\frac1n\sum_i[y_i\ln p_i+(1-y_i)\ln(1-p_i)]+\frac{\lambda}{2}\|\beta\|_2^2.\]

    Чтобы не хранить полную матрицу Грама размера \(n\times n\), применена аппроксимация Нистрема:

    \[\Phi(X)=K(X,L)K(L,L)^{-1/2},\]

    где \(L\) — набор опорных точек. Параметры ядра и \(\lambda\) подбирались по validation. Для оптимизации использован самостоятельно реализованный RMSProp.
    """),
        dataframe_html(klr_grid.head(12)),
        mo.md(f"**Лучшая конфигурация KLR:** {klr_best_text}. Validation AP={best_klr_info['val_ap']:.4f}, F1={best_klr_info['val_f1']:.4f}."),
        mo.md(r"""
    ## 2.4. Ядерный SVM

    С помощью `sklearn.svm.SVC` исследованы линейное, полиномиальное и RBF-ядра. Подбирались коэффициент \(C\), степень полинома и параметр \(\gamma\). Для компенсации дисбаланса использован `class_weight='balanced'`. Выбор модели выполнялся по AP на validation.
    """),
        dataframe_html(svc_grid.head(15)),
        mo.md(f"**Лучшая конфигурация SVC:** {svc_best_text}. Validation AP={best_svc_info['val_ap']:.4f}, F1={best_svc_info['val_f1']:.4f}."),
        mo.md("## 2.5. Сравнение лучших моделей на тестовой выборке"),
        dataframe_html(comparison),
        fig_grids, fig_cm, fig_curves,
        mo.md(f"""
    ### Итоговый вывод

    По главному критерию AP на тестовой выборке лучшей из трёх моделей оказалась **{best_test['Модель']}** (AP={best_test['AP']:.4f}, F1={best_test['F1']:.4f}). При интерпретации учитываются и Precision, и Recall: повышение полноты обычно сопровождается ростом ложноположительных срабатываний. Результаты всех конфигураций сохранены в папке `{OUTPUT_FOLDER}`.

    **Ограничения эксперимента:** ядерные модели обучались на общей подвыборке train, а не на всём train. KLR использует приближение Нистрема. Эти ограничения уменьшают затраты памяти и времени, но могут влиять на качество относительно точного полного ядерного алгоритма.
    """),
    ])
    report
    return


if __name__ == "__main__":
    app.run()
