import marimo

__generated_with = "0.24.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import io
    import os
    import html
    import warnings
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix, roc_curve, precision_recall_curve,
        roc_auc_score, average_precision_score, classification_report,
        hamming_loss
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    warnings.filterwarnings("ignore")
    np.random.seed(42)
    plt.rcParams["figure.dpi"] = 110

    # ------------------------------------------------------------------
    # Общие вспомогательные функции
    # ------------------------------------------------------------------
    def add_intercept(X):
        return np.column_stack([np.ones(X.shape[0]), np.asarray(X, dtype=float)])

    def make_stratify_for_multilabel(Y):
        codes = np.array(["".join(map(str, row.astype(int))) for row in Y])
        _, counts = np.unique(codes, return_counts=True)
        return codes if len(counts) > 1 and counts.min() >= 2 else None

    def split_scale(X, y, stratify=None, random_state=42):
        X_train_raw, X_tmp_raw, y_train, y_tmp = train_test_split(
            X, y, test_size=0.40, random_state=random_state, stratify=stratify
        )
        strat_tmp = y_tmp if np.asarray(y_tmp).ndim == 1 else make_stratify_for_multilabel(y_tmp)
        X_val_raw, X_test_raw, y_val, y_test = train_test_split(
            X_tmp_raw, y_tmp, test_size=0.50, random_state=random_state,
            stratify=strat_tmp
        )
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_raw)
        X_val = scaler.transform(X_val_raw)
        X_test = scaler.transform(X_test_raw)
        return (
            add_intercept(X_train), add_intercept(X_val), add_intercept(X_test),
            y_train, y_val, y_test, scaler,
            X_train_raw.shape[0], X_val_raw.shape[0], X_test_raw.shape[0]
        )

    def balanced_sample_weights(y01):
        y01 = np.asarray(y01).astype(int)
        n = len(y01)
        positives = max(int(np.sum(y01 == 1)), 1)
        negatives = max(int(np.sum(y01 == 0)), 1)
        weights = np.where(y01 == 1, n / (2.0 * positives), n / (2.0 * negatives))
        return weights / np.mean(weights)

    def sigmoid(z):
        z = np.clip(np.asarray(z, dtype=float), -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z))

    class RMSPropOptimizer:
        """Полно-пакетный RMSProp для бинарных линейных моделей."""
        def __init__(self, lr=0.015, max_iter=350, tol=1e-6, beta=0.9, eps=1e-8):
            self.lr = lr
            self.max_iter = max_iter
            self.tol = tol
            self.beta = beta
            self.eps = eps

        def optimize(self, X, y_pm, objective_grad, objective_value):
            w = np.zeros(X.shape[1], dtype=float)
            avg_sq = np.zeros_like(w)
            history = {"loss": [], "grad_norm": []}
            for _step in range(self.max_iter):
                grad = objective_grad(X, y_pm, w)
                loss_value = objective_value(X, y_pm, w)
                grad_norm = float(np.linalg.norm(grad))
                history["loss"].append(float(loss_value))
                history["grad_norm"].append(grad_norm)
                if not np.isfinite(grad_norm) or not np.isfinite(loss_value):
                    break
                if grad_norm < self.tol:
                    break
                avg_sq = self.beta * avg_sq + (1.0 - self.beta) * (grad ** 2)
                w -= self.lr * grad / (np.sqrt(avg_sq) + self.eps)
            return w, history

    class CustomLogisticRegression:
        """Логистическая регрессия с Log-Loss и RMSProp."""
        def __init__(self, lr=0.015, max_iter=350, tol=1e-6, l2=1e-4, balanced=True):
            self.lr, self.max_iter, self.tol = lr, max_iter, tol
            self.l2, self.balanced = l2, balanced
            self.w = None
            self.history = None

        def fit(self, X, y01):
            y01 = np.asarray(y01).astype(int)
            y_pm = 2.0 * y01 - 1.0
            sample_w = balanced_sample_weights(y01) if self.balanced else np.ones(len(y01))
            denom = sample_w.sum()
            penalty = np.ones(X.shape[1], dtype=float)
            penalty[0] = 0.0  # свободный коэффициент не регуляризуется

            def loss_fn(Xb, yb, w):
                margins = yb * (Xb @ w)
                return np.sum(sample_w * np.logaddexp(0.0, -margins)) / denom + 0.5 * self.l2 * np.sum((penalty * w) ** 2)

            def grad_fn(Xb, yb, w):
                margins = yb * (Xb @ w)
                prob_neg = sigmoid(-margins)
                grad = Xb.T @ (sample_w * (-yb) * prob_neg) / denom
                return grad + self.l2 * penalty * w

            optimizer = RMSPropOptimizer(lr=self.lr, max_iter=self.max_iter, tol=self.tol)
            self.w, self.history = optimizer.optimize(X, y_pm, grad_fn, loss_fn)
            return self

        def decision_function(self, X):
            return np.asarray(X) @ self.w

        def predict_proba(self, X):
            p1 = sigmoid(self.decision_function(X))
            return np.column_stack([1.0 - p1, p1])

        def predict(self, X, threshold=0.5):
            return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    class CustomLinearSVM:
        """Линейный SVM с hinge loss и RMSProp."""
        def __init__(self, lr=0.008, max_iter=400, tol=1e-6, C=0.5, balanced=True):
            self.lr, self.max_iter, self.tol = lr, max_iter, tol
            self.C, self.balanced = C, balanced
            self.w = None
            self.history = None

        def fit(self, X, y01):
            y01 = np.asarray(y01).astype(int)
            y_pm = 2.0 * y01 - 1.0
            sample_w = balanced_sample_weights(y01) if self.balanced else np.ones(len(y01))
            denom = sample_w.sum()
            penalty = np.ones(X.shape[1], dtype=float)
            penalty[0] = 0.0  # intercept не штрафуется

            def loss_fn(Xb, yb, w):
                margins = yb * (Xb @ w)
                hinge = np.maximum(0.0, 1.0 - margins)
                return 0.5 * np.sum((penalty * w) ** 2) + self.C * np.sum(sample_w * hinge) / denom

            def grad_fn(Xb, yb, w):
                margins = yb * (Xb @ w)
                active = (margins < 1.0).astype(float)
                return penalty * w - self.C * (Xb.T @ (sample_w * yb * active)) / denom

            optimizer = RMSPropOptimizer(lr=self.lr, max_iter=self.max_iter, tol=self.tol)
            self.w, self.history = optimizer.optimize(X, y_pm, grad_fn, loss_fn)
            return self

        def decision_function(self, X):
            return np.asarray(X) @ self.w

        def predict(self, X, threshold=0.0):
            return (self.decision_function(X) >= threshold).astype(int)

    def best_f1_threshold(y_true, scores):
        y_true = np.asarray(y_true).astype(int)
        scores = np.asarray(scores, dtype=float)
        if not np.all(np.isfinite(scores)):
            scores = np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=-1.0)
        candidates = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, 121)))
        if len(candidates) == 0:
            return 0.5
        best_thr, best_f1 = float(candidates[0]), -1.0
        for threshold in candidates:
            pred = (scores >= threshold).astype(int)
            score = f1_score(y_true, pred, zero_division=0)
            if score > best_f1 + 1e-12:
                best_thr, best_f1 = float(threshold), float(score)
            elif abs(score - best_f1) <= 1e-12 and abs(float(threshold) - 0.5) < abs(best_thr - 0.5):
                best_thr = float(threshold)
        return best_thr

    def evaluate_binary(y_true, scores, threshold):
        y_true = np.asarray(y_true).astype(int)
        scores = np.asarray(scores, dtype=float)
        predictions = (scores >= threshold).astype(int)
        return {
            "Threshold": float(threshold),
            "Accuracy": accuracy_score(y_true, predictions),
            "Precision": precision_score(y_true, predictions, zero_division=0),
            "Recall": recall_score(y_true, predictions, zero_division=0),
            "F1": f1_score(y_true, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_true, scores),
            "AP": average_precision_score(y_true, scores),
            "CM": confusion_matrix(y_true, predictions, labels=[0, 1]),
            "Predictions": predictions,
        }

    def train_multiclass_ovr(X_train, y_train, classes, max_iter=220):
        models = {}
        for class_value in classes:
            y_binary = (y_train == class_value).astype(int)
            model = CustomLogisticRegression(lr=0.015, max_iter=max_iter, tol=1e-5, l2=1e-3, balanced=True)
            models[class_value] = model.fit(X_train, y_binary)
        return models

    def predict_multiclass_ovr(models, X, classes):
        scores = np.column_stack([models[c].decision_function(X) for c in classes])
        return np.asarray(classes)[np.argmax(scores, axis=1)]

    def train_multiclass_ovo(X_train, y_train, classes, max_iter=220):
        models = {}
        for i in range(len(classes)):
            for j in range(i + 1, len(classes)):
                c1, c2 = classes[i], classes[j]
                mask = (y_train == c1) | (y_train == c2)
                y_pair = (y_train[mask] == c1).astype(int)
                model = CustomLogisticRegression(lr=0.015, max_iter=max_iter, tol=1e-5, l2=1e-3, balanced=True)
                models[(c1, c2)] = model.fit(X_train[mask], y_pair)
        return models

    def predict_multiclass_ovo(models, X, classes):
        votes = {c: np.zeros(X.shape[0], dtype=int) for c in classes}
        confidence = {c: np.zeros(X.shape[0], dtype=float) for c in classes}
        for (c1, c2), model in models.items():
            score = model.decision_function(X)
            first_wins = score >= 0.0
            votes[c1] += first_wins.astype(int)
            votes[c2] += (~first_wins).astype(int)
            confidence[c1] += score
            confidence[c2] -= score
        vote_matrix = np.column_stack([votes[c] for c in classes])
        conf_matrix = np.column_stack([confidence[c] for c in classes])
        # Сначала максимум голосов, затем суммарная уверенность.
        max_votes = vote_matrix.max(axis=1, keepdims=True)
        tied_conf = np.where(vote_matrix == max_votes, conf_matrix, -np.inf)
        return np.asarray(classes)[np.argmax(tied_conf, axis=1)]

    def multilabel_metrics(Y_true, Y_pred):
        return {
            "Subset accuracy": accuracy_score(Y_true, Y_pred),
            "Micro-F1": f1_score(Y_true, Y_pred, average="micro", zero_division=0),
            "Macro-F1": f1_score(Y_true, Y_pred, average="macro", zero_division=0),
            "Samples-F1": f1_score(Y_true, Y_pred, average="samples", zero_division=0),
            "Hamming loss": hamming_loss(Y_true, Y_pred),
        }

    def fit_multilabel_independent(X_train, Y_train, X_val, Y_val, X_test, max_iter=220):
        models, thresholds = [], []
        for j in range(Y_train.shape[1]):
            model = CustomLogisticRegression(lr=0.015, max_iter=max_iter, tol=1e-5, l2=1e-3, balanced=True)
            model.fit(X_train, Y_train[:, j])
            threshold = best_f1_threshold(Y_val[:, j], model.predict_proba(X_val)[:, 1])
            models.append(model)
            thresholds.append(threshold)
        val_scores = np.column_stack([m.predict_proba(X_val)[:, 1] for m in models])
        test_scores = np.column_stack([m.predict_proba(X_test)[:, 1] for m in models])
        Y_pred = (test_scores >= np.asarray(thresholds)).astype(int)
        return models, np.asarray(thresholds), val_scores, test_scores, Y_pred

    def fit_multilabel_chain(X_train, Y_train, X_val, Y_val, X_test, max_iter=220):
        models, thresholds = [], []
        Xtr_aug = X_train.copy()
        Xval_aug = X_val.copy()
        # На обучении используются истинные предыдущие метки (teacher forcing).
        # На validation/test — предсказанные предыдущие метки.
        for j in range(Y_train.shape[1]):
            model = CustomLogisticRegression(lr=0.015, max_iter=max_iter, tol=1e-5, l2=1e-3, balanced=True)
            model.fit(Xtr_aug, Y_train[:, j])
            val_score = model.predict_proba(Xval_aug)[:, 1]
            threshold = best_f1_threshold(Y_val[:, j], val_score)
            val_pred_previous = (val_score >= threshold).astype(int)
            models.append(model)
            thresholds.append(threshold)
            Xtr_aug = np.column_stack([Xtr_aug, Y_train[:, j]])
            Xval_aug = np.column_stack([Xval_aug, val_pred_previous])

        Xtest_aug = X_test.copy()
        test_scores_columns = []
        predictions_columns = []
        for j, model in enumerate(models):
            score = model.predict_proba(Xtest_aug)[:, 1]
            prediction = (score >= thresholds[j]).astype(int)
            test_scores_columns.append(score)
            predictions_columns.append(prediction)
            Xtest_aug = np.column_stack([Xtest_aug, prediction])
        test_scores = np.column_stack(test_scores_columns)
        Y_pred = np.column_stack(predictions_columns)
        return models, np.asarray(thresholds), test_scores, Y_pred

    def fig_to_svg(fig):
        buffer = io.StringIO()
        fig.savefig(buffer, format="svg", bbox_inches="tight")
        svg = buffer.getvalue()
        plt.close(fig)
        return svg

    def dataframe_html(frame, digits=4):
        return frame.to_html(index=False, border=0, classes="report-table", float_format=lambda value: f"{value:.{digits}f}")

    report_parts = []
    def add_section(title, body):
        report_parts.append(f"<section><h2>{title}</h2>{body}</section>")

    # ------------------------------------------------------------------
    # Загрузка и формирование датасета (различается для вариантов)
    # ------------------------------------------------------------------
    from sklearn.datasets import fetch_california_housing
    housing = fetch_california_housing(as_frame=True)
    housing_df = housing.frame.copy()
    housing_df = housing_df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    dataset_title = "California Housing — классификация стоимости жилья"
    dataset_description = (
        "Набор содержит агрегированные характеристики переписных районов Калифорнии по данным переписи 1990 года. "
        "Один объект — район (block group), а не отдельный дом. Исходный набор содержит 20 640 наблюдений, "
        "8 числовых признаков и целевое значение MedHouseVal в сотнях тысяч долларов."
    )

    # Бинарная постановка: район с медианной стоимостью жилья не ниже 250 000 долларов.
    binary_target = (housing_df["MedHouseVal"].to_numpy() >= 2.5).astype(int)
    binary_target_name = "MedHouseVal ≥ 2.5 (сотни тысяч долларов)"
    positive_class_text = "район с медианной стоимостью жилья не ниже 250 000 долларов"
    negative_class_text = "район с медианной стоимостью жилья ниже 250 000 долларов"
    binary_frame = housing_df.drop(columns=["MedHouseVal"])

    # Многоклассовая постановка: три ценовые группы по фиксированным границам.
    multi_y = housing_df["MedHouseVal"].to_numpy()
    multiclass_target = np.digitize(multi_y, bins=[1.5, 3.0]).astype(int)
    multiclass_frame = housing_df.drop(columns=["MedHouseVal"])
    class_names = {0: "Низкая", 1: "Средняя", 2: "Высокая"}
    multiclass_description = "0 — менее 150 тыс. долларов; 1 — от 150 до 300 тыс.; 2 — 300 тыс. долларов и более"

    # Многометочная постановка: высокая стоимость и высокая средняя заселённость.
    # Столбцы-источники самих меток исключены из X, чтобы избежать прямой утечки.
    high_value_label = (housing_df["MedHouseVal"].to_numpy() >= 3.0).astype(int)
    occupancy_cut = float(housing_df["AveOccup"].median())
    high_occupancy_label = (housing_df["AveOccup"].to_numpy() >= occupancy_cut).astype(int)
    multilabel_target = np.column_stack([high_value_label, high_occupancy_label])
    multilabel_names = ["Высокая стоимость района", "Высокая средняя заселённость"]
    multilabel_frame = housing_df.drop(columns=["MedHouseVal", "AveOccup"])
    dataset_description += f" Порог высокой заселённости для многометочной задачи — медиана AveOccup={occupancy_cut:.3f}."


    # ------------------------------------------------------------------
    # 2.1 Подготовка данных и бинарная классификация
    # ------------------------------------------------------------------
    X_bin_raw = binary_frame.to_numpy(dtype=float)
    y_bin = np.asarray(binary_target).astype(int)
    b = split_scale(X_bin_raw, y_bin, stratify=y_bin)
    Xtr_b, Xval_b, Xte_b, ytr_b, yval_b, yte_b = b[:6]
    ntr_b, nval_b, nte_b = b[7], b[8], b[9]

    positive_rate = float(np.mean(y_bin))
    add_section("2.1. Подготовка набора данных", f"""
      <p><b>Датасет:</b> {dataset_title}. {dataset_description}</p>
      <ul>
        <li>Объектов в основной выборке: <b>{len(y_bin):,}</b>.</li>
        <li>Признаков бинарной задачи: <b>{X_bin_raw.shape[1]}</b>.</li>
        <li>Целевая переменная: <code>{binary_target_name}</code>.</li>
        <li>Положительный класс (+1): {positive_class_text}.</li>
        <li>Отрицательный класс (-1): {negative_class_text}.</li>
        <li>Доля положительного класса: <b>{positive_rate:.2%}</b>.</li>
        <li>Разбиение: train {ntr_b:,}, validation {nval_b:,}, test {nte_b:,} (60/20/20).</li>
      </ul>
      <p>Категориальные поля предварительно преобразованы в индикаторные признаки, числовые признаки стандартизированы. StandardScaler обучен только на train, чтобы не допустить утечку статистик validation/test.</p>
      <p>Метки перекодированы по правилу <code>ỹ = 2y − 1</code> для внутренних функций потерь. В метриках используются обозначения 0 и 1.</p>
    """)

    # Собственные модели бинарной классификации
    custom_log = CustomLogisticRegression(lr=0.015, max_iter=450, tol=1e-6, l2=1e-4, balanced=True).fit(Xtr_b, ytr_b)
    log_val_score = custom_log.predict_proba(Xval_b)[:, 1]
    log_test_score = custom_log.predict_proba(Xte_b)[:, 1]
    log_threshold = best_f1_threshold(yval_b, log_val_score)
    log_eval = evaluate_binary(yte_b, log_test_score, log_threshold)

    custom_svm = CustomLinearSVM(lr=0.008, max_iter=500, tol=1e-6, C=0.5, balanced=True).fit(Xtr_b, ytr_b)
    svm_val_score = custom_svm.decision_function(Xval_b)
    svm_test_score = custom_svm.decision_function(Xte_b)
    svm_threshold = best_f1_threshold(yval_b, svm_val_score)
    svm_eval = evaluate_binary(yte_b, svm_test_score, svm_threshold)

    # Библиотечные модели scikit-learn
    sk_log = LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs", random_state=42)
    sk_log.fit(Xtr_b[:, 1:], ytr_b)
    sk_log_val_score = sk_log.predict_proba(Xval_b[:, 1:])[:, 1]
    sk_log_test_score = sk_log.predict_proba(Xte_b[:, 1:])[:, 1]
    sk_log_threshold = best_f1_threshold(yval_b, sk_log_val_score)
    sk_log_eval = evaluate_binary(yte_b, sk_log_test_score, sk_log_threshold)

    sk_svm = LinearSVC(C=0.5, class_weight="balanced", max_iter=8000, random_state=42)
    sk_svm.fit(Xtr_b[:, 1:], ytr_b)
    sk_svm_val_score = sk_svm.decision_function(Xval_b[:, 1:])
    sk_svm_test_score = sk_svm.decision_function(Xte_b[:, 1:])
    sk_svm_threshold = best_f1_threshold(yval_b, sk_svm_val_score)
    sk_svm_eval = evaluate_binary(yte_b, sk_svm_test_score, sk_svm_threshold)

    binary_models = {
        "Своя логистическая регрессия": (log_eval, log_test_score),
        "Свой Linear SVM": (svm_eval, svm_test_score),
        "sklearn LogisticRegression": (sk_log_eval, sk_log_test_score),
        "sklearn LinearSVC": (sk_svm_eval, sk_svm_test_score),
    }
    binary_rows = []
    for model_name, (metrics, _) in binary_models.items():
        binary_rows.append({"Модель": model_name, "Порог": metrics["Threshold"], "Accuracy": metrics["Accuracy"],
                            "Precision": metrics["Precision"], "Recall": metrics["Recall"], "F1": metrics["F1"],
                            "ROC-AUC": metrics["ROC-AUC"], "AP": metrics["AP"]})
    binary_results = pd.DataFrame(binary_rows)
    add_section("2.2.1–2.2.3. Бинарная классификация и сравнение с scikit-learn", f"""
      <p>Самостоятельно реализованы логистическая регрессия с Log-Loss и линейный SVM с Hinge Loss. Для оптимизации используется RMSProp. Порог классификации для каждой модели подобран по validation с максимизацией F1; тестовая выборка в подборе порога не участвовала.</p>
      <p>Сравнение выполнено с библиотечными <code>LogisticRegression</code> и <code>LinearSVC</code>. Учитывая возможный дисбаланс классов, собственные и библиотечные модели используют сбалансированные веса классов.</p>
      {dataframe_html(binary_results)}
      <p><b>Базовая доля положительного класса:</b> {positive_rate:.2%}. Accuracy необходимо рассматривать вместе с F1, ROC-AUC и AP, поскольку при дисбалансе классов высокая Accuracy может быть достигнута за счёт преобладающего класса.</p>
    """)

    # Binary diagnostic plots
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, title, metrics in [(axes[0], "Собственная логистическая регрессия", log_eval), (axes[1], "Собственный Linear SVM", svm_eval)]:
        cm = metrics["CM"]
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(title)
        ax.set_xlabel("Предсказано")
        ax.set_ylabel("Истинный класс")
        ax.set_xticks([0, 1], labels=["0", "1"])
        ax.set_yticks([0, 1], labels=["0", "1"])
        for (r, c), value in np.ndenumerate(cm):
            ax.text(c, r, str(value), ha="center", va="center")
    fig.tight_layout()
    binary_cm_svg = fig_to_svg(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for model_name, (_, score_values) in binary_models.items():
        fpr, tpr, _thresholds = roc_curve(yte_b, score_values)
        auc_value = roc_auc_score(yte_b, score_values)
        ax.plot(fpr, tpr, label=f"{model_name} (AUC={auc_value:.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Случайный классификатор")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC-кривые на тестовой выборке")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    roc_svg = fig_to_svg(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for model_name, (_, score_values) in binary_models.items():
        precision, recall, _thresholds = precision_recall_curve(yte_b, score_values)
        ap_value = average_precision_score(yte_b, score_values)
        ax.step(recall, precision, where="post", label=f"{model_name} (AP={ap_value:.3f})")
    ax.axhline(positive_rate, color="gray", linestyle="--", label=f"Базовая доля={positive_rate:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("PR-кривые на тестовой выборке")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    pr_svg = fig_to_svg(fig)
    add_section("Визуальная оценка бинарной классификации", f"<h3>Матрицы ошибок собственных моделей</h3>{binary_cm_svg}<h3>ROC-кривые</h3>{roc_svg}<h3>Ступенчатые PR-кривые</h3>{pr_svg}")

    # ------------------------------------------------------------------
    # 2.3.1–2.3.2 Многоклассовая классификация: OvR и OvO
    # ------------------------------------------------------------------
    X_multi_raw = multiclass_frame.to_numpy(dtype=float)
    y_multi = np.asarray(multiclass_target).astype(int)
    classes = np.unique(y_multi)
    mc = split_scale(X_multi_raw, y_multi, stratify=y_multi)
    Xtr_m, Xval_m, Xte_m, ytr_m, yval_m, yte_m = mc[:6]

    ovr_models = train_multiclass_ovr(Xtr_m, ytr_m, classes, max_iter=220)
    pred_ovr = predict_multiclass_ovr(ovr_models, Xte_m, classes)
    ovo_models = train_multiclass_ovo(Xtr_m, ytr_m, classes, max_iter=220)
    pred_ovo = predict_multiclass_ovo(ovo_models, Xte_m, classes)

    mc_rows = []
    mc_reports = {}
    for method_name, pred in [("One-vs-Rest", pred_ovr), ("One-vs-One", pred_ovo)]:
        report_dict = classification_report(yte_m, pred, labels=classes, output_dict=True, zero_division=0)
        mc_reports[method_name] = report_dict
        mc_rows.append({"Метод": method_name, "Accuracy": accuracy_score(yte_m, pred),
                        "Macro-F1": f1_score(yte_m, pred, average="macro", zero_division=0),
                        "Weighted-F1": f1_score(yte_m, pred, average="weighted", zero_division=0)})
    multiclass_results = pd.DataFrame(mc_rows)
    class_distribution = pd.DataFrame({
        "Класс": [class_names.get(int(c), str(c)) for c in classes],
        "Количество": [int(np.sum(y_multi == c)) for c in classes],
        "Доля": [float(np.mean(y_multi == c)) for c in classes],
    })
    class_report_rows = []
    for class_value in classes:
        row_name = str(class_value)
        display_name = class_names.get(int(class_value), row_name)
        row = {"Класс": display_name}
        for method_name in ["One-vs-Rest", "One-vs-One"]:
            row[method_name + " F1"] = mc_reports[method_name].get(row_name, {}).get("f1-score", 0.0)
        class_report_rows.append(row)
    per_class_results = pd.DataFrame(class_report_rows)
    add_section("2.3.1–2.3.2. Многоклассовая классификация", f"""
      <p>Целевая переменная преобразована в {len(classes)} класса: {multiclass_description}. Для решения используются две стратегии на основе собственной логистической регрессии.</p>
      <ul><li><b>One-vs-Rest:</b> для каждого класса обучается отдельный бинарный классификатор «этот класс против остальных», затем выбирается класс с максимальным выходом.</li>
      <li><b>One-vs-One:</b> обучается классификатор для каждой пары классов; итог определяется голосованием, при равенстве учитывается величина отступа.</li></ul>
      <h3>Распределение классов</h3>{dataframe_html(class_distribution)}
      <h3>Сравнение на тестовой выборке</h3>{dataframe_html(multiclass_results)}
      <h3>F1 по классам</h3>{dataframe_html(per_class_results)}
    """)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, title, pred in [(axes[0], "One-vs-Rest", pred_ovr), (axes[1], "One-vs-One", pred_ovo)]:
        cm = confusion_matrix(yte_m, pred, labels=classes)
        ax.imshow(cm, cmap="Blues")
        ax.set_title(title)
        ax.set_xlabel("Предсказанный класс")
        ax.set_ylabel("Истинный класс")
        ax.set_xticks(range(len(classes)), labels=[class_names.get(int(c), str(c)) for c in classes], rotation=30, ha="right")
        ax.set_yticks(range(len(classes)), labels=[class_names.get(int(c), str(c)) for c in classes])
        for (r, c), value in np.ndenumerate(cm):
            ax.text(c, r, str(value), ha="center", va="center", fontsize=8)
    fig.tight_layout()
    add_section("Матрицы ошибок многоклассовой классификации", fig_to_svg(fig))

    # ------------------------------------------------------------------
    # 2.3.1–2.3.2 Многометочная классификация: независимые модели и цепочки
    # ------------------------------------------------------------------
    X_ml_raw = multilabel_frame.to_numpy(dtype=float)
    Y_ml = np.asarray(multilabel_target).astype(int)
    ml = split_scale(X_ml_raw, Y_ml, stratify=make_stratify_for_multilabel(Y_ml))
    Xtr_l, Xval_l, Xte_l, Ytr_l, Yval_l, Yte_l = ml[:6]

    independent_models, independent_thresholds, independent_val_scores, independent_test_scores, pred_independent = fit_multilabel_independent(
        Xtr_l, Ytr_l, Xval_l, Yval_l, Xte_l, max_iter=220
    )
    chain_models, chain_thresholds, chain_test_scores, pred_chain = fit_multilabel_chain(
        Xtr_l, Ytr_l, Xval_l, Yval_l, Xte_l, max_iter=220
    )

    ml_ind_metrics = multilabel_metrics(Yte_l, pred_independent)
    ml_chain_metrics = multilabel_metrics(Yte_l, pred_chain)
    ml_rows = [{"Метод": "Независимая классификация", **ml_ind_metrics},
               {"Метод": "Цепочки классификаторов", **ml_chain_metrics}]
    multilabel_results = pd.DataFrame(ml_rows)
    per_label_rows = []
    for j, label_name in enumerate(multilabel_names):
        per_label_rows.append({
            "Метка": label_name,
            "Доля положительных в test": float(Yte_l[:, j].mean()),
            "Порог independent": float(independent_thresholds[j]),
            "F1 independent": f1_score(Yte_l[:, j], pred_independent[:, j], zero_division=0),
            "Порог chain": float(chain_thresholds[j]),
            "F1 chain": f1_score(Yte_l[:, j], pred_chain[:, j], zero_division=0),
        })
    per_label_results = pd.DataFrame(per_label_rows)
    add_section("2.3.1–2.3.2. Многометочная классификация", f"""
      <p>Для каждого объекта одновременно определяются несколько меток: {", ".join(multilabel_names)}. Метки формируются по описанным в разделе 2.1 правилам. Исходные столбцы, из которых непосредственно построены целевые метки, исключены из признаков, чтобы избежать прямой утечки целевой информации.</p>
      <ul><li><b>Независимая классификация:</b> отдельная логистическая регрессия обучается для каждой метки.</li>
      <li><b>Цепочки классификаторов:</b> каждая следующая модель получает исходные признаки и предсказания предыдущих меток.</li></ul>
      <p>Пороги для каждой метки подобраны на validation по F1. Качество на тестовой выборке оценивается по subset accuracy, micro/macro/samples F1 и Hamming loss.</p>
      <h3>Общие метрики</h3>{dataframe_html(multilabel_results)}
      <h3>Результаты по отдельным меткам</h3>{dataframe_html(per_label_results)}
    """)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    metric_names = ["Micro-F1", "Macro-F1", "Subset accuracy"]
    x_positions = np.arange(len(metric_names))
    width = 0.35
    values_ind = [ml_ind_metrics[m] for m in metric_names]
    values_chain = [ml_chain_metrics[m] for m in metric_names]
    ax.bar(x_positions - width / 2, values_ind, width, label="Независимые")
    ax.bar(x_positions + width / 2, values_chain, width, label="Цепочки")
    ax.set_xticks(x_positions, metric_names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Значение метрики")
    ax.set_title("Сравнение методов многометочной классификации")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    add_section("Сравнение многометочных методов", fig_to_svg(fig))

    # ------------------------------------------------------------------
    # Сохранение результатов
    # ------------------------------------------------------------------
    output_dir = "lab5_housing_results"
    os.makedirs(output_dir, exist_ok=True)
    binary_results.to_csv(os.path.join(output_dir, "binary_classification_metrics.csv"), index=False, encoding="utf-8-sig")
    multiclass_results.to_csv(os.path.join(output_dir, "multiclass_metrics.csv"), index=False, encoding="utf-8-sig")
    per_class_results.to_csv(os.path.join(output_dir, "multiclass_per_class_f1.csv"), index=False, encoding="utf-8-sig")
    multilabel_results.to_csv(os.path.join(output_dir, "multilabel_metrics.csv"), index=False, encoding="utf-8-sig")
    per_label_results.to_csv(os.path.join(output_dir, "multilabel_per_label_metrics.csv"), index=False, encoding="utf-8-sig")

    add_section("Заключение", f"""
      <p>В работе выполнены три постановки классификации на выбранном наборе данных: бинарная, многоклассовая и многометочная.</p>
      <ol>
        <li>Для бинарной задачи самостоятельно реализованы логистическая регрессия (Log-Loss) и линейный SVM (Hinge Loss), оптимизация выполнена RMSProp. Пороги выбраны по validation, качество оценено Accuracy, Precision, Recall, F1, ROC-AUC и Average Precision.</li>
        <li>Собственные бинарные модели сопоставлены с <code>LogisticRegression</code> и <code>LinearSVC</code> из scikit-learn.</li>
        <li>Для многоклассовой задачи реализованы One-vs-Rest и One-vs-One на основе логистической регрессии.</li>
        <li>Для многометочной задачи реализованы независимая классификация и цепочки классификаторов; пороги отдельных меток подобраны на validation.</li>
      </ol>
      <p>Результаты сохранены в папку <code>{output_dir}</code>. Численные выводы следует делать по таблицам, сформированным при фактическом запуске, а не переносить заранее заданные значения из примеров.</p>
    """)

    css = """
    <style>
      body {font-family: Arial, sans-serif; line-height: 1.55; color: #222;}
      h1 {font-size: 1.8rem; margin-bottom: .3rem;}
      h2 {font-size: 1.35rem; border-bottom: 1px solid #ddd; padding-bottom: .35rem; margin-top: 1.6rem;}
      h3 {font-size: 1.05rem; margin-top: 1rem;}
      section {margin: 1.0rem 0 1.5rem 0;}
      .report-table {border-collapse: collapse; width: 100%; margin: .8rem 0 1.2rem 0; font-size: .9rem;}
      .report-table th, .report-table td {border: 1px solid #ddd; padding: 6px 8px; text-align: left;}
      .report-table th {background: #f2f4f7;}
      svg {max-width: 100%; height: auto;}
      code {background: #f2f2f2; padding: 1px 4px; border-radius: 3px;}
    </style>
    """
    html_report = "<div class='lab-report'>" + css + f"<h1>Лабораторная работа №5 — {dataset_title}</h1>" + "".join(report_parts) + "</div>"
    mo.Html(html_report)


if __name__ == "__main__":
    app.run()
