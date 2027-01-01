import marimo

__generated_with = "0.24.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    # Лабораторная работа №4. Вся реализация находится в одной ячейке,
    # чтобы исключить повторное объявление имён в разных ячейках Marimo.
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import io
    import base64
    import warnings
    from pathlib import Path
    from abc import ABC, abstractmethod
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_squared_error
    from sklearn.linear_model import Lasso, Ridge

    warnings.filterwarnings("ignore")
    np.random.seed(42)
    plt.rcParams["figure.dpi"] = 105
    sns.set_theme(style="whitegrid")

    blocks = []

    def add_md(text):
        blocks.append(mo.md(text))

    def add_table(title, frame, max_rows=None):
        add_md("### " + title)
        view = frame.copy()
        if max_rows is not None:
            view = view.head(max_rows)
        html = view.to_html(index=False, border=0, classes="dataframe", float_format=lambda x: f"{x:.5g}")
        blocks.append(mo.Html("<div style='overflow-x:auto'>" + html + "</div>"))

    def add_figure(fig):
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=130, bbox_inches="tight")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        blocks.append(mo.Html(
            "<div style='width:100%;overflow-x:auto'><img "
            "style='max-width:100%;height:auto' src='data:image/png;base64," + encoded + "'></div>"
        ))
        plt.close(fig)

    def rmse(y_true, y_pred):
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))

    add_md(r"""
    # Лабораторная работа №4. L1- и L2-регуляризация линейной регрессии

    В работе исследуются регуляризация линейной модели, отбор признаков,
    аналитические решения МНК и Ridge, а также влияние L2-регуляризации
    на процесс градиентной оптимизации.
    """)

    # ------------------------------------------------------------------
    # 2.1. Загрузка и подготовка набора данных
    # ------------------------------------------------------------------
    from sklearn.datasets import fetch_california_housing
    housing = fetch_california_housing(as_frame=True)
    df_raw = housing.frame.copy()
    if "MedHouseVal" not in df_raw.columns:
        df_raw["MedHouseVal"] = housing.target
    TARGET_NAME = "MedHouseVal"
    DATASET_TITLE = "California Housing"
    SOURCE_ROWS = 20640
    OUTPUT_DIRECTORY = "lab4_housing_results"
    DATASET_DESCRIPTION = (
        "**California Housing** — данные переписи населения США 1990 года. "
        "Каждая строка описывает переписную группу (район), а не отдельный дом. "
        "В источнике 20 640 объектов, 8 исходных числовых признаков и целевая "
        "переменная MedHouseVal — медианная стоимость жилья в сотнях тысяч долларов. "
        "Пропусков в стандартной версии датасета нет."
    )

    if not isinstance(df_raw, pd.DataFrame) or df_raw.empty:
        raise RuntimeError("Не удалось получить непустой DataFrame с исходными данными.")

    add_md("## 2.1. Подготовка набора данных\n\n" + DATASET_DESCRIPTION)
    overview = pd.DataFrame({
        "Показатель": ["Число объектов в источнике", "Число объектов в эксперименте", "Исходных входных признаков", "Целевая переменная", "Пропусков до обработки"],
        "Значение": [SOURCE_ROWS, len(df_raw), len(df_raw.columns) - 1, TARGET_NAME, int(df_raw.isna().sum().sum())]
    })
    add_table("Характеристики набора данных", overview)
    add_table("Первые строки", df_raw.head(5))

    # Инженерия признаков выполняется по смыслу предметной области.
    feature_base = df_raw.drop(columns=[TARGET_NAME]).copy()
    y_all = df_raw[TARGET_NAME].astype(float).to_numpy()
    feature_base["RoomsPerOccupant"] = feature_base["AveRooms"] / feature_base["AveOccup"].clip(lower=1e-6)
    feature_base["BedroomShare"] = feature_base["AveBedrms"] / feature_base["AveRooms"].clip(lower=1e-6)
    feature_base["IncomePerOccupant"] = feature_base["MedInc"] / feature_base["AveOccup"].clip(lower=1e-6)
    ENGINEERED_FEATURES = [
        ("RoomsPerOccupant", "Среднее число комнат на одного жителя; характеризует обеспеченность жилой площадью."),
        ("BedroomShare", "Доля спален среди среднего количества комнат; приближённо описывает структуру жилья."),
        ("IncomePerOccupant", "Медианный доход на одного жителя как относительный показатель обеспеченности."),
    ]

    # Сохраняем пространство после предметно обусловленной инженерии,
    # но до преобразований для линеаризации.
    feature_before_linear = feature_base.copy()
    feature_base["MedInc_log1p"] = np.log1p(feature_base["MedInc"].clip(lower=0))
    feature_base["Population_log1p"] = np.log1p(feature_base["Population"].clip(lower=0))
    feature_base["AveOccup_log1p"] = np.log1p(feature_base["AveOccup"].clip(lower=0))
    TRANSFORMED_FEATURES = [
        ("MedInc_log1p", "Логарифмирование медианного дохода сжимает правый хвост распределения."),
        ("Population_log1p", "Логарифмирование численности населения уменьшает влияние очень крупных районов."),
        ("AveOccup_log1p", "Логарифмирование среднего размера домохозяйства смягчает влияние экстремальных значений."),
    ]
    LINEARIZATION_PAIRS = [
        ("MedInc", "MedInc_log1p", "Проверяем, становится ли зависимость стоимости жилья от дохода ближе к линейной после логарифмирования."),
        ("Population", "Population_log1p", "Проверяем преобразование правосторонне асимметричной численности населения."),
        ("AveOccup", "AveOccup_log1p", "Проверяем, уменьшает ли логарифмирование влияние районов с необычно высокой заселённостью."),
    ]
    feature_final = feature_base.copy()

    # Приведение к конечным числовым значениям. Медианы вычисляются в
    # рамках подготовительного набора; исходные наборы не содержат пропусков,
    # а замены нужны главным образом для защитной обработки деления на ноль.
    feature_before_linear = feature_before_linear.replace([np.inf, -np.inf], np.nan)
    feature_final = feature_final.replace([np.inf, -np.inf], np.nan)
    feature_before_linear = feature_before_linear.fillna(feature_before_linear.median(numeric_only=True)).fillna(0.0)
    feature_final = feature_final.fillna(feature_final.median(numeric_only=True)).fillna(0.0)
    feature_names = feature_final.columns.tolist()

    engineered_rows = []
    for feature_name, explanation in ENGINEERED_FEATURES:
        engineered_rows.append({"Новый признак": feature_name, "Интерпретация": explanation})
    for feature_name, explanation in TRANSFORMED_FEATURES:
        engineered_rows.append({"Преобразованный признак": feature_name, "Интерпретация": explanation})
    add_table("Созданные и преобразованные признаки", pd.DataFrame(engineered_rows))

    # Разделение выполняется до масштабирования: scaler обучается только на train.
    X_train_df, X_temp_df, y_train, y_temp = train_test_split(
        feature_final, y_all, test_size=0.40, random_state=42
    )
    X_val_df, X_test_df, y_val, y_test = train_test_split(
        X_temp_df, y_temp, test_size=0.50, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_df)
    X_val = scaler.transform(X_val_df)
    X_test = scaler.transform(X_test_df)
    X_train = np.asarray(X_train, dtype=float)
    X_val = np.asarray(X_val, dtype=float)
    X_test = np.asarray(X_test, dtype=float)

    split_info = pd.DataFrame({
        "Выборка": ["Train", "Validation", "Test"],
        "Объекты": [len(y_train), len(y_val), len(y_test)],
        "Доля": ["60%", "20%", "20%"]
    })
    add_table("Разбиение на выборки", split_info)
    add_md(
        f"Используется **{X_train.shape[1]} признаков** после инженерии и линеаризации. "
        f"Масштабирование выполнено по статистикам только обучающей выборки. "
        f"Свободный коэффициент учитывается центрированием целевой переменной; "
        f"он не включается в штрафы L1/L2."
    )

    # ------------------------------------------------------------------
    # Корреляционный анализ до/после линеаризации (требование 2.3.1)
    # ------------------------------------------------------------------
    add_md("## 2.3.1. Формирование расширенного признакового пространства")
    corr_before = feature_before_linear.corr(method="pearson")
    corr_after = feature_final.corr(method="pearson")
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    sns.heatmap(corr_before, cmap="coolwarm", vmin=-1, vmax=1, center=0, ax=axes[0], cbar=False)
    axes[0].set_title("До линеаризации")
    sns.heatmap(corr_after, cmap="coolwarm", vmin=-1, vmax=1, center=0, ax=axes[1], cbar=True)
    axes[1].set_title("После добавления преобразованных признаков")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=90, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
    plt.tight_layout()
    add_figure(fig)

    lin_rows = []
    sample_for_plot = df_raw.sample(min(1800, len(df_raw)), random_state=42)
    for original, transformed, explanation in LINEARIZATION_PAIRS:
        before_corr = float(pd.Series(feature_before_linear[original]).corr(pd.Series(y_all)))
        after_corr = float(pd.Series(feature_final[transformed]).corr(pd.Series(y_all)))
        lin_rows.append({
            "Исходный признак": original,
            "Преобразование": transformed,
            "Pearson до": before_corr,
            "Pearson после": after_corr,
            "Изменение |r|": abs(after_corr) - abs(before_corr),
            "Комментарий": explanation
        })
    add_table("Сравнение корреляции с целевой переменной до и после преобразований", pd.DataFrame(lin_rows))

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    plot_idx = sample_for_plot.index
    y_plot = pd.Series(y_all, index=df_raw.index).loc[plot_idx]
    for j, (original, transformed, explanation) in enumerate(LINEARIZATION_PAIRS):
        axes[0, j].scatter(feature_before_linear.loc[plot_idx, original], y_plot, alpha=0.25, s=9)
        axes[0, j].set_xlabel(original)
        axes[0, j].set_ylabel(TARGET_NAME)
        axes[0, j].set_title("До преобразования")
        axes[1, j].scatter(feature_final.loc[plot_idx, transformed], y_plot, alpha=0.25, s=9)
        axes[1, j].set_xlabel(transformed)
        axes[1, j].set_ylabel(TARGET_NAME)
        axes[1, j].set_title("После преобразования")
    plt.tight_layout()
    add_figure(fig)
    add_md(
        "Преобразования не удаляют исходные столбцы: в расширенном пространстве одновременно "
        "остаются исходные, предметно сконструированные и преобразованные признаки. "
        "Сравнение корреляций показывает, улучшилось ли линейное представление именно в этой выборке; "
        "логарифмирование само по себе не гарантирует роста корреляции."
    )

    # ------------------------------------------------------------------
    # 2.1. Математическое описание L1/L2 (в терминах методички)
    # ------------------------------------------------------------------
    add_md(r"""
    ## 2.1. Математическое описание регуляризации

    Пусть базовый функционал ошибки равен $Q(w)$, а регуляризованный функционал:
    $F(w)=Q(w)+R(w)$. Штраф применяется только к коэффициентам признаков;
    свободный член не регуляризуется.

    **L1-регуляризация (Lasso):**
    $$R_{L_1}(w)=\lambda\|w\|_1=\lambda\sum_{j=1}^{d}|w_j|.$$
    Субградиент векторно: $\partial R_{L_1}(w)=\lambda\,\operatorname{sign}(w)$;
    при $w_j=0$ соответствующая компонента субградиента может принимать любое значение
    из $[-\lambda,\lambda]$. Классическая первая производная в этих точках не существует.
    Гессиан равен нулевой матрице там, где все $w_j\ne0$; в точках с нулевой
    компонентой вторая производная L1-штрафа не существует.

    **L2-регуляризация (Ridge):**
    $$R_{L_2}(w)=\frac{\lambda}{2}\|w\|_2^2,\qquad
    \nabla R_{L_2}(w)=\lambda w,\qquad H_{L_2}(w)=\lambda I.$$
    Производные существуют при всех $w$.

    Для MSE $Q(w)=\frac{1}{n}\|Xw-y\|_2^2$:
    $$F_{L_1}(w)=\frac{1}{n}\|Xw-y\|_2^2+\lambda\|w\|_1,$$
    $$F_{L_2}(w)=\frac{1}{n}\|Xw-y\|_2^2+\frac{\lambda}{2}\|w\|_2^2.$$
    """)

    # ------------------------------------------------------------------
    # 2.2. Архитектура: общий интерфейс функционала, регуляризатор и optimizer
    # ------------------------------------------------------------------
    add_md("## 2.2. Расширение программной реализации\n\nРеализация разделена на базовый функционал ошибки, обёртку регуляризации, оптимизатор и линейную модель. Это позволяет подключать L1/L2 независимо от базовой ошибки.")

    class BaseLoss(ABC):
        @abstractmethod
        def loss(self, X, y, w):
            raise NotImplementedError
        @abstractmethod
        def grad(self, X, y, w):
            raise NotImplementedError
        def hessian(self, X, y, w):
            return None

    class MSELoss(BaseLoss):
        def loss(self, X, y, w):
            residual = X @ w - y
            return float(np.mean(residual ** 2))
        def grad(self, X, y, w):
            return (2.0 / X.shape[0]) * X.T @ (X @ w - y)
        def hessian(self, X, y, w):
            return (2.0 / X.shape[0]) * (X.T @ X)

    class MAELoss(BaseLoss):
        def loss(self, X, y, w):
            return float(np.mean(np.abs(X @ w - y)))
        def grad(self, X, y, w):
            # Субградиент модуля; sign(0)=0 — допустимый выбор из [-1, 1].
            return (1.0 / X.shape[0]) * X.T @ np.sign(X @ w - y)
        def hessian(self, X, y, w):
            residual = X @ w - y
            if np.any(np.abs(residual) < 1e-10):
                return None
            return np.zeros((X.shape[1], X.shape[1]), dtype=float)

    class HuberLoss(BaseLoss):
        def __init__(self, delta):
            self.delta = float(delta)
        def loss(self, X, y, w):
            residual = X @ w - y
            absolute = np.abs(residual)
            values = np.where(
                absolute <= self.delta,
                0.5 * residual ** 2,
                self.delta * (absolute - 0.5 * self.delta)
            )
            return float(np.mean(values))
        def grad(self, X, y, w):
            residual = X @ w - y
            clipped = np.clip(residual, -self.delta, self.delta)
            return (1.0 / X.shape[0]) * X.T @ clipped
        def hessian(self, X, y, w):
            residual = X @ w - y
            if np.any(np.isclose(np.abs(residual), self.delta, atol=1e-10)):
                return None
            diagonal = (np.abs(residual) < self.delta).astype(float)
            return (X.T * diagonal) @ X / X.shape[0]

    class RegularizedLoss(BaseLoss):
        def __init__(self, base_loss, l1=0.0, l2=0.0):
            self.base_loss = base_loss
            self.l1 = float(l1)
            self.l2 = float(l2)
        def loss(self, X, y, w):
            value = self.base_loss.loss(X, y, w)
            if self.l1:
                value += self.l1 * np.sum(np.abs(w))
            if self.l2:
                value += 0.5 * self.l2 * np.sum(w ** 2)
            return float(value)
        def grad(self, X, y, w):
            gradient = self.base_loss.grad(X, y, w).copy()
            if self.l1:
                gradient += self.l1 * np.sign(w)
            if self.l2:
                gradient += self.l2 * w
            return gradient
        def hessian(self, X, y, w):
            if self.l1 and np.any(np.abs(w) < 1e-10):
                return None
            hessian = self.base_loss.hessian(X, y, w)
            if hessian is None:
                return None
            if self.l2:
                hessian = hessian + self.l2 * np.eye(len(w))
            return hessian

    class BaseOptimizer(ABC):
        def __init__(self, loss, lr=0.01, max_iter=300, tol=1e-6, **kwargs):
            self.loss = loss
            self.lr = float(lr)
            self.max_iter = int(max_iter)
            self.tol = float(tol)
            self.kwargs = kwargs
        def init_state(self, dimension):
            return {}
        @abstractmethod
        def step(self, X, y, w, state):
            raise NotImplementedError
        def optimize(self, X, y, w0=None):
            _, dimension = X.shape
            w = np.zeros(dimension) if w0 is None else np.asarray(w0, dtype=float).copy()
            state = self.init_state(dimension)
            history = {"loss": [], "grad_norm": [], "cond": []}
            self.converged = False
            for iteration in range(self.max_iter):
                gradient = self.loss.grad(X, y, w)
                gradient_norm = float(np.linalg.norm(gradient))
                history["loss"].append(self.loss.loss(X, y, w))
                history["grad_norm"].append(gradient_norm)
                if iteration % 20 == 0 or iteration == self.max_iter - 1:
                    hessian = self.loss.hessian(X, y, w)
                    history["cond"].append(condition_number(hessian))
                else:
                    history["cond"].append(np.nan)
                if not np.isfinite(gradient_norm):
                    break
                if gradient_norm < self.tol:
                    self.converged = True
                    break
                w = self.step(X, y, w, state)
                threshold = float(self.kwargs.get("zero_threshold", 0.0))
                if threshold > 0:
                    w[np.abs(w) < threshold] = 0.0
                if not np.all(np.isfinite(w)):
                    break
            return w, history

    def condition_number(hessian):
        if hessian is None:
            return np.nan
        try:
            eigenvalues = np.linalg.eigvalsh(hessian)
            smallest = float(np.min(eigenvalues))
            largest = float(np.max(eigenvalues))
            if smallest <= 1e-12:
                return np.inf
            return largest / smallest
        except np.linalg.LinAlgError:
            return np.nan

    class GDOptimizer(BaseOptimizer):
        def step(self, X, y, w, state):
            return w - self.lr * self.loss.grad(X, y, w)

    class RMSPropOptimizer(BaseOptimizer):
        def init_state(self, dimension):
            return {"square_average": np.zeros(dimension)}
        def step(self, X, y, w, state):
            beta = float(self.kwargs.get("beta", 0.9))
            epsilon = float(self.kwargs.get("epsilon", 1e-8))
            gradient = self.loss.grad(X, y, w)
            state["square_average"] = beta * state["square_average"] + (1.0 - beta) * gradient ** 2
            return w - self.lr * gradient / (np.sqrt(state["square_average"]) + epsilon)

    class LinearRegressionCustom:
        def __init__(self, loss, optimizer_class, **optimizer_kwargs):
            self.loss = loss
            self.optimizer_class = optimizer_class
            self.optimizer_kwargs = optimizer_kwargs
            self.coef_ = None
            self.intercept_ = 0.0
            self.history_ = None
            self.converged_ = False
        def fit(self, X, y):
            self.intercept_ = float(np.mean(y))
            centered_y = y - self.intercept_
            optimizer = self.optimizer_class(self.loss, **self.optimizer_kwargs)
            self.coef_, self.history_ = optimizer.optimize(X, centered_y)
            self.converged_ = optimizer.converged
            return self
        def predict(self, X):
            return X @ self.coef_ + self.intercept_

    architecture_table = pd.DataFrame([
        {"Компонент": "BaseLoss", "Назначение": "Общий интерфейс loss / grad / hessian"},
        {"Компонент": "RegularizedLoss", "Назначение": "Добавляет штрафы L1 и/или L2 к базовой ошибке"},
        {"Компонент": "GDOptimizer", "Назначение": "Градиентный спуск для собственной L1-модели"},
        {"Компонент": "RMSPropOptimizer", "Назначение": "Дополнительный оптимизатор для экспериментов с L2"},
        {"Компонент": "LinearRegressionCustom", "Назначение": "Обучение, хранение коэффициентов и прогнозирование"},
    ])
    add_table("Компоненты программной архитектуры", architecture_table)

    # ------------------------------------------------------------------
    # 2.3.2–2.3.4. Собственная L1, sklearn Lasso, отбор признаков
    # ------------------------------------------------------------------
    add_md("## 2.3.2. Реализация линейной модели с L1-регуляризацией\n\nИспользуется MSE + L1. Для второго варианта после каждого шага GD дополнительно зануляются веса, модуль которых меньше выбранного порога.")

    lambda_l1_grid = [1e-4, 1e-3, 1e-2, 5e-2, 1e-1, 2.5e-1]
    lr_l1_grid = [1e-3, 5e-3, 1e-2, 2e-2]
    zero_threshold = 0.01 * float(np.std(y_train))
    search_count = min(4500, len(y_train))
    val_count = min(3000, len(y_val))
    X_search = X_train[:search_count]
    y_search = y_train[:search_count]
    X_val_search = X_val[:val_count]
    y_val_search = y_val[:val_count]

    def tune_custom_l1(use_threshold):
        best = {"rmse": np.inf, "lambda": None, "lr": None}
        for lam_value in lambda_l1_grid:
            for lr_value in lr_l1_grid:
                loss_obj = RegularizedLoss(MSELoss(), l1=lam_value)
                model = LinearRegressionCustom(
                    loss_obj, GDOptimizer, lr=lr_value, max_iter=220, tol=1e-6,
                    zero_threshold=(zero_threshold if use_threshold else 0.0)
                ).fit(X_search, y_search)
                score = rmse(y_val_search, model.predict(X_val_search))
                if np.isfinite(score) and score < best["rmse"]:
                    best.update({"rmse": score, "lambda": lam_value, "lr": lr_value})
        return best

    best_l1_plain = tune_custom_l1(False)
    best_l1_threshold = tune_custom_l1(True)

    model_l1_plain = LinearRegressionCustom(
        RegularizedLoss(MSELoss(), l1=best_l1_plain["lambda"]), GDOptimizer,
        lr=best_l1_plain["lr"], max_iter=450, tol=1e-6
    ).fit(X_train, y_train)
    model_l1_threshold = LinearRegressionCustom(
        RegularizedLoss(MSELoss(), l1=best_l1_threshold["lambda"]), GDOptimizer,
        lr=best_l1_threshold["lr"], max_iter=450, tol=1e-6,
        zero_threshold=zero_threshold
    ).fit(X_train, y_train)

    lasso_alpha_grid = [value / 2.0 for value in lambda_l1_grid]
    best_lasso = {"rmse": np.inf, "alpha": None, "model": None}
    for alpha_value in lasso_alpha_grid:
        candidate = Lasso(alpha=alpha_value, max_iter=20000, tol=1e-5, selection="cyclic")
        candidate.fit(X_train, y_train)
        score = rmse(y_val, candidate.predict(X_val))
        if np.isfinite(score) and score < best_lasso["rmse"]:
            best_lasso.update({"rmse": score, "alpha": alpha_value, "model": candidate})

    l1_test_rows = [
        {"Модель": "Собственная L1 без зануления", "lambda / alpha": best_l1_plain["lambda"], "lr": best_l1_plain["lr"], "Validation RMSE": best_l1_plain["rmse"], "Test RMSE": rmse(y_test, model_l1_plain.predict(X_test)), "Нулевых весов": int(np.sum(np.abs(model_l1_plain.coef_) < 1e-8))},
        {"Модель": "Собственная L1 с порогом", "lambda / alpha": best_l1_threshold["lambda"], "lr": best_l1_threshold["lr"], "Validation RMSE": best_l1_threshold["rmse"], "Test RMSE": rmse(y_test, model_l1_threshold.predict(X_test)), "Нулевых весов": int(np.sum(np.abs(model_l1_threshold.coef_) < 1e-8))},
        {"Модель": "scikit-learn Lasso", "lambda / alpha": best_lasso["alpha"], "lr": np.nan, "Validation RMSE": best_lasso["rmse"], "Test RMSE": rmse(y_test, best_lasso["model"].predict(X_test)), "Нулевых весов": int(np.sum(np.abs(best_lasso["model"].coef_) < 1e-8))},
    ]
    l1_results = pd.DataFrame(l1_test_rows)
    add_table("Сравнение трёх L1-моделей", l1_results)
    add_md(
        f"Для варианта с дополнительным занулением выбран порог "
        f"$\\varepsilon_w={zero_threshold:.5g}$ — 1% стандартного отклонения целевой переменной. "
        "Это дополнительная эвристика, а не часть классического Lasso. "
        "Для согласования нормировок собственная функция использует "
        "$MSE+\\lambda\\|w\\|_1$, а sklearn Lasso — "
        "$\\frac{{1}}{{2n}}\\|Xw-y\\|^2+\\alpha\\|w\\|_1$; "
        "поэтому в поиске используется $\\alpha=\\lambda/2$."
    )

    coef_table = pd.DataFrame({
        "Признак": feature_names,
        "Своя L1": model_l1_plain.coef_,
        "Своя L1 + порог": model_l1_threshold.coef_,
        "sklearn Lasso": best_lasso["model"].coef_,
    })
    intercept_row = pd.DataFrame([{
        "Признак": "Intercept (свободный член)",
        "Своя L1": model_l1_plain.intercept_,
        "Своя L1 + порог": model_l1_threshold.intercept_,
        "sklearn Lasso": best_lasso["model"].intercept_,
    }])
    coef_table = pd.concat([coef_table, intercept_row], ignore_index=True)
    add_table("Итоговые коэффициенты L1-моделей (включая свободный член)", coef_table)

    lasso_coef = best_lasso["model"].coef_
    selected_indices = np.where(np.abs(lasso_coef) > 1e-7)[0]
    if len(selected_indices) < 2:
        selected_indices = np.argsort(np.abs(lasso_coef))[-min(2, len(lasso_coef)):]
    selected_names = [feature_names[i] for i in selected_indices]
    selection_table = pd.DataFrame({
        "Признак": feature_names,
        "Коэффициент Lasso": lasso_coef,
        "Отобран": np.abs(lasso_coef) > 1e-7
    }).sort_values("Отобран", ascending=False)
    add_table("Какие признаки оставила Lasso", selection_table)

    add_md("## 2.3.3–2.3.4. Сравнение с Lasso и анализ отбора признаков")
    corr_all = pd.DataFrame(X_train, columns=feature_names).corr()
    corr_selected = pd.DataFrame(X_train[:, selected_indices], columns=selected_names).corr()
    fig, axes = plt.subplots(1, 2, figsize=(17, 7))
    sns.heatmap(corr_all, cmap="coolwarm", vmin=-1, vmax=1, center=0, ax=axes[0], cbar=False)
    axes[0].set_title(f"До отбора: {len(feature_names)} признаков")
    sns.heatmap(corr_selected, cmap="coolwarm", vmin=-1, vmax=1, center=0, ax=axes[1], cbar=True)
    axes[1].set_title(f"После Lasso: {len(selected_names)} признаков")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=90, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
    plt.tight_layout()
    add_figure(fig)
    add_md(
        f"Lasso оставила **{len(selected_names)} из {len(feature_names)} признаков** "
        f"при пороге $|w_j|>10^{{-7}}$. Сравнение корреляционных матриц показывает, "
        "как меняется взаимосвязь между оставшимися признаками после отбора. "
        "Сокращение числа признаков не гарантирует улучшения качества: это проверяется "
        "по единой тестовой метрике RMSE в таблице выше."
    )

    # ------------------------------------------------------------------
    # 2.4.1. Аналитическое решение OLS
    # ------------------------------------------------------------------
    add_md(r"""
    ## 2.4.1. Аналитическое решение линейной регрессии

    Для центрированной целевой переменной используется нормальное уравнение
    $$w^*=(X^TX)^{-1}X^Ty.$$
    На практике вычисление выполняется устойчивым методом SVD через
    `numpy.linalg.lstsq`, что эквивалентно решению МНК и устойчивее явного обращения
    матрицы при мультиколлинеарности. Свободный член восстанавливается как среднее $y_{train}$.
    """)
    y_mean_train = float(np.mean(y_train))
    y_centered = y_train - y_mean_train
    w_ols, _, rank_ols, singular_values = np.linalg.lstsq(X_train, y_centered, rcond=None)
    pred_ols = X_test @ w_ols + y_mean_train
    rmse_ols = rmse(y_test, pred_ols)
    add_table("Аналитическое решение OLS", pd.DataFrame([
        {"Метрика": "Test RMSE", "Значение": rmse_ols},
        {"Метрика": "Ранг X", "Значение": int(rank_ols)},
        {"Метрика": "Число признаков", "Значение": int(X_train.shape[1])},
        {"Метрика": "Число обусловленности X (по сингулярным значениям)", "Значение": float(singular_values[0] / singular_values[-1]) if len(singular_values) and singular_values[-1] > 0 else np.inf},
    ]))

    # ------------------------------------------------------------------
    # 2.4.2–2.4.3. Аналитический Ridge и sklearn Ridge
    # ------------------------------------------------------------------
    add_md(r"""
    ## 2.4.2. Аналитическая линейная регрессия с L2-регуляризацией

    При функционале $\frac12\|Xw-y\|_2^2+\frac{\lambda}{2}\|w\|_2^2$
    решение имеет вид
    $$w^*=(X^TX+\lambda I)^{-1}X^Ty.$$
    Коэффициент $\lambda$ подбирается по validation. Для численной устойчивости
    используется решение линейной системы, а не явное обращение матрицы.
    """)
    ridge_lambda_grid = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    XTX = X_train.T @ X_train
    XTy = X_train.T @ y_centered
    best_ridge_analytic = {"val_rmse": np.inf, "lambda": None, "coef": None}
    identity = np.eye(X_train.shape[1])
    for lam_value in ridge_lambda_grid:
        candidate_w = np.linalg.solve(XTX + lam_value * identity, XTy)
        candidate_pred = X_val @ candidate_w + y_mean_train
        score = rmse(y_val, candidate_pred)
        if score < best_ridge_analytic["val_rmse"]:
            best_ridge_analytic.update({"val_rmse": score, "lambda": lam_value, "coef": candidate_w})
    pred_ridge_analytic = X_test @ best_ridge_analytic["coef"] + y_mean_train
    rmse_ridge_analytic = rmse(y_test, pred_ridge_analytic)

    add_md("## 2.4.3. Сравнение с Ridge библиотеки scikit-learn")
    best_ridge_sklearn = {"val_rmse": np.inf, "lambda": None, "model": None}
    for alpha_value in ridge_lambda_grid:
        candidate_model = Ridge(alpha=alpha_value, fit_intercept=True, solver="lsqr")
        candidate_model.fit(X_train, y_train)
        score = rmse(y_val, candidate_model.predict(X_val))
        if score < best_ridge_sklearn["val_rmse"]:
            best_ridge_sklearn.update({"val_rmse": score, "lambda": alpha_value, "model": candidate_model})
    rmse_ridge_sklearn = rmse(y_test, best_ridge_sklearn["model"].predict(X_test))

    ridge_compare = pd.DataFrame([
        {"Модель": "OLS (собственная аналитическая)", "lambda": 0.0, "Validation RMSE": np.nan, "Test RMSE": rmse_ols},
        {"Модель": "Ridge (собственная аналитическая)", "lambda": best_ridge_analytic["lambda"], "Validation RMSE": best_ridge_analytic["val_rmse"], "Test RMSE": rmse_ridge_analytic},
        {"Модель": "Ridge (scikit-learn)", "lambda": best_ridge_sklearn["lambda"], "Validation RMSE": best_ridge_sklearn["val_rmse"], "Test RMSE": rmse_ridge_sklearn},
    ])
    add_table("Сравнение OLS и Ridge", ridge_compare)
    ridge_coef_table = pd.DataFrame({
        "Признак": feature_names,
        "OLS": w_ols,
        "Ridge аналитический": best_ridge_analytic["coef"],
        "Ridge sklearn": best_ridge_sklearn["model"].coef_
    })
    add_table("Сравнение коэффициентов OLS и Ridge", ridge_coef_table)
    add_md(
        "В sklearn Ridge используется тот же вид квадратичного штрафа, поэтому параметр `alpha` "
        "сопоставляется с $\\lambda$ аналитического решения. Небольшие расхождения возможны "
        "из-за используемых численных алгоритмов и допуска."
    )

    # ------------------------------------------------------------------
    # 2.4.4. Влияние L2 на оптимизацию: RMSProp для MSE, MAE, Huber
    # ------------------------------------------------------------------
    add_md(r"""
    ## 2.4.4. Исследование влияния L2-регуляризации на оптимизацию

    В предыдущей лабораторной использовались GD, Momentum и Adam. В качестве
    дополнительного метода выбран **RMSProp**. Для каждого базового функционала
    (MSE, MAE, Huber) сравниваются обучение без регуляризации и обучение с L2.

    Для критерия остановки используется одна точность:
    $$\|\nabla F(w^{(k)})\|_2<\varepsilon,\qquad \varepsilon=10^{-6}.$$
    """)

    HUBER_DELTA = 0.5
    loss_factories = {
        "MSE": lambda: MSELoss(),
        "MAE": lambda: MAELoss(),
        "Huber": lambda: HuberLoss(delta=HUBER_DELTA),
    }
    rms_lr_grid = [1e-3, 3e-3, 1e-2, 3e-2]
    rms_l2_grid = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    X_search_rms = X_train[:min(3500, len(X_train))]
    y_search_rms = y_train[:len(X_search_rms)]
    X_val_rms = X_val[:min(2500, len(X_val))]
    y_val_rms = y_val[:len(X_val_rms)]

    def tune_rmsprop(base_loss_factory, use_l2):
        best = {"val_rmse": np.inf, "lr": None, "lambda": 0.0}
        if use_l2:
            combinations = [(lr_value, lam_value) for lr_value in rms_lr_grid for lam_value in rms_l2_grid]
        else:
            combinations = [(lr_value, 0.0) for lr_value in rms_lr_grid]
        for lr_value, lam_value in combinations:
            loss_obj = RegularizedLoss(base_loss_factory(), l2=lam_value)
            model = LinearRegressionCustom(
                loss_obj, RMSPropOptimizer, lr=lr_value, max_iter=160, tol=1e-6, beta=0.9
            ).fit(X_search_rms, y_search_rms)
            score = rmse(y_val_rms, model.predict(X_val_rms))
            if np.isfinite(score) and score < best["val_rmse"]:
                best.update({"val_rmse": score, "lr": lr_value, "lambda": lam_value})
        return best

    l2_results = {}
    l2_summary_rows = []
    for loss_name, factory in loss_factories.items():
        for use_l2 in [False, True]:
            tuned = tune_rmsprop(factory, use_l2)
            loss_obj = RegularizedLoss(factory(), l2=tuned["lambda"] if use_l2 else 0.0)
            fitted = LinearRegressionCustom(
                loss_obj, RMSPropOptimizer, lr=tuned["lr"], max_iter=350, tol=1e-6, beta=0.9
            ).fit(X_train, y_train)
            test_score = rmse(y_test, fitted.predict(X_test))
            key = (loss_name, "С L2" if use_l2 else "Без L2")
            l2_results[key] = fitted
            final_grad = fitted.history_["grad_norm"][-1] if fitted.history_["grad_norm"] else np.nan
            l2_summary_rows.append({
                "Функционал": loss_name,
                "Вариант": key[1],
                "lambda": tuned["lambda"] if use_l2 else 0.0,
                "lr": tuned["lr"],
                "Validation RMSE": tuned["val_rmse"],
                "Test RMSE": test_score,
                "Итераций": len(fitted.history_["grad_norm"]),
                "Финальная норма градиента": final_grad,
                "Критерий достигнут": fitted.converged_
            })
    l2_results_table = pd.DataFrame(l2_summary_rows)
    add_table("RMSProp: сравнение без L2 и с L2", l2_results_table)

    fig, axes = plt.subplots(3, 3, figsize=(17, 13))
    for row_index, loss_name in enumerate(loss_factories.keys()):
        for variant, color in [("Без L2", "tab:blue"), ("С L2", "tab:orange")]:
            hist = l2_results[(loss_name, variant)].history_
            axes[row_index, 0].plot(hist["grad_norm"], label=variant, color=color, linewidth=1.2)
            cond_values = np.asarray(hist["cond"], dtype=float)
            finite_mask = np.isfinite(cond_values)
            axes[row_index, 1].plot(np.where(finite_mask)[0], cond_values[finite_mask], marker=".", label=variant, color=color, linewidth=1.2)
            inf_mask = np.isinf(cond_values)
            if np.any(inf_mask):
                axes[row_index, 1].scatter(np.where(inf_mask)[0], np.full(np.sum(inf_mask), 1e12), marker="x", color=color, label=f"{variant}: inf")
            axes[row_index, 2].plot(hist["loss"], label=variant, color=color, linewidth=1.2)
        axes[row_index, 0].axhline(1e-6, color="red", linestyle="--", linewidth=1, label="epsilon=1e-6")
        axes[row_index, 0].set_yscale("log")
        axes[row_index, 0].set_title(f"{loss_name}: норма градиента")
        axes[row_index, 1].set_yscale("log")
        axes[row_index, 1].set_title(f"{loss_name}: обусловленность")
        axes[row_index, 2].set_title(f"{loss_name}: F(w)")
        for column_index in range(3):
            axes[row_index, column_index].set_xlabel("Итерация")
            axes[row_index, column_index].grid(True, alpha=0.25)
            axes[row_index, column_index].legend(fontsize=8)
    plt.tight_layout()
    add_figure(fig)

    add_md(r"""
    **Интерпретация гессиана.** Для MSE гессиан существует всюду и постоянен.
    Для MAE классический гессиан равен нулю почти всюду и не определён в точках
    нулевой невязки; поэтому обусловленность без L2 может быть бесконечной или
    не определённой. После добавления L2 штраф добавляет $\lambda I$ там, где
    гессиан базовой части определён. Для Huber гессиан зависит от того, какие
    остатки находятся внутри квадратичного участка $|r_i|<\delta$.

    Критерий остановки оценивается по норме полного градиента (для MAE — выбранного
    субградиента). Если он не достиг $10^{-6}$ за заданное число итераций, это
    фиксируется как «не достигнут», а не подменяется выводом об успешной сходимости.
    """)

    # ------------------------------------------------------------------
    # Итог, сохранение артефактов и заключение
    # ------------------------------------------------------------------
    add_md("## Итоговое заключение")
    add_md(
        f"В работе использован набор **{DATASET_TITLE}**. Сформировано расширенное "
        f"признаковое пространство из {len(feature_names)} признаков. Реализованы "
        "собственные варианты MSE + L1, аналитические решения OLS/Ridge и сравнение "
        "с Lasso/Ridge из scikit-learn. Для исследования динамики использован RMSProp "
        "с MSE, MAE и Huber — с L2 и без него. Итоговое качество всех вариантов "
        "сопоставляется по RMSE на одной тестовой выборке."
    )

    output_dir = Path.cwd() / OUTPUT_DIRECTORY
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_final.assign(**{TARGET_NAME: y_all}).to_csv(output_dir / "expanded_features.csv", index=False)
    coef_table.to_csv(output_dir / "l1_coefficients.csv", index=False)
    l1_results.to_csv(output_dir / "l1_model_comparison.csv", index=False)
    ridge_compare.to_csv(output_dir / "ols_ridge_comparison.csv", index=False)
    l2_results_table.to_csv(output_dir / "rmsprop_l2_comparison.csv", index=False)
    add_md(f"**Файлы результатов сохранены в:** `{output_dir}`")

    mo.vstack(blocks)
    return


if __name__ == "__main__":
    app.run()
