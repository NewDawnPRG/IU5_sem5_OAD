import marimo

__generated_with = "0.25.0"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo

    def build_report():
        import base64
        import html
        import io
        import warnings
        from pathlib import Path

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        from sklearn.datasets import fetch_california_housing
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.linear_model import LinearRegression, QuantileRegressor, SGDRegressor
        from sklearn.metrics import mean_absolute_error, mean_squared_error
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler

        # --------------------------------------------------------------
        # Общие настройки и функции вывода отчёта
        # --------------------------------------------------------------
        np.random.seed(42)
        plt.rcParams["figure.dpi"] = 110
        pd.set_option("display.max_columns", 100)
        pd.set_option("display.width", 160)

        report_blocks = []

        report_blocks.append(
            mo.Html(
                """
                <style>
                  .lab3-report {font-family: Arial, sans-serif; color: #202124; line-height: 1.5;}
                  .lab3-report h1 {font-size: 1.7rem; margin: 0 0 1rem;}
                  .lab3-report h2 {font-size: 1.35rem; margin: 1.8rem 0 .7rem; padding-bottom: .35rem; border-bottom: 1px solid #ddd;}
                  .lab3-report h3 {font-size: 1.05rem; margin: 1rem 0 .5rem;}
                  .lab3-report p {margin: .45rem 0;}
                  .lab3-report .data-table {border-collapse: collapse; width: 100%; font-size: .85rem; margin: .5rem 0 1rem; display: block; overflow-x: auto;}
                  .lab3-report .data-table th, .lab3-report .data-table td {border: 1px solid #ddd; padding: 6px 9px; text-align: left; vertical-align: top;}
                  .lab3-report .data-table th {background: #f2f4f7; font-weight: 600;}
                  .lab3-report .chart {margin: .8rem 0 1.2rem;}
                  .lab3-report .chart img {max-width: 100%; height: auto;}
                  .lab3-report code {background: #f3f4f6; padding: 1px 4px; border-radius: 3px;}
                  .lab3-report .note {padding: .65rem .85rem; background: #f5f7fa; border-left: 3px solid #75849a; margin: .7rem 0;}
                </style>
                <div class="lab3-report">
                  <h1>Лабораторная работа №3. Линейная регрессия и градиентная оптимизация</h1>
                </div>
                """
            )
        )

        def table_html(table, title=None, max_rows=100):
            if not isinstance(table, pd.DataFrame):
                table = pd.DataFrame(table)
            title_html = f"<h3>{html.escape(str(title))}</h3>" if title else ""
            return title_html + table.to_html(
                border=0,
                classes="data-table",
                escape=True,
                max_rows=max_rows,
                na_rep="—",
                float_format=lambda value: f"{value:,.5g}",
            )

        def figure_html(figure, alt_text):
            image_buffer = io.BytesIO()
            figure.savefig(
                image_buffer,
                format="png",
                dpi=125,
                bbox_inches="tight",
                facecolor="white",
            )
            plt.close(figure)
            encoded_image = base64.b64encode(image_buffer.getvalue()).decode("ascii")
            return (
                '<figure class="chart"><img '
                f'src="data:image/png;base64,{encoded_image}" '
                f'alt="{html.escape(str(alt_text))}"></figure>'
            )

        def add_section(title, body=""):
            report_blocks.append(
                mo.Html(
                    '<section class="lab3-report">'
                    f'<h2>{html.escape(str(title))}</h2>{body}</section>'
                )
            )

        def add_markdown(markdown_text):
            report_blocks.append(mo.md(markdown_text))

        def rmse(y_true, y_pred):
            return float(np.sqrt(mean_squared_error(y_true, y_pred)))

        def safe_float(value, digits=6):
            try:
                numeric_value = float(value)
                if not np.isfinite(numeric_value):
                    return str(numeric_value)
                return f"{numeric_value:.{digits}g}"
            except (TypeError, ValueError):
                return str(value)

        # --------------------------------------------------------------
        # 2.1. Загрузка и подготовка набора данных
        # --------------------------------------------------------------
        try:
            housing_dataset = fetch_california_housing(as_frame=True)
        except Exception as download_error:
            raise RuntimeError(
                "Не удалось загрузить California Housing через scikit-learn. "
                "При первом запуске требуется доступ к Интернету для загрузки датасета. "
                "После успешной загрузки scikit-learn сохранит его в локальный кэш. "
                f"Подробности: {download_error}"
            ) from download_error

        raw_frame = housing_dataset.frame.copy()
        target_column = "MedHouseVal"
        if target_column not in raw_frame.columns:
            raise ValueError(
                "В загруженном датасете не найден столбец MedHouseVal. "
                "Проверьте версию scikit-learn и результат загрузки."
            )

        original_rows = len(raw_frame)
        raw_frame = raw_frame.replace([np.inf, -np.inf], np.nan)
        missing_before = int(raw_frame.isna().sum().sum())
        if raw_frame.isna().any().any():
            # В штатной версии California Housing пропусков нет. Этот блок
            # оставлен для надёжности: медиана рассчитывается только по X.
            feature_columns = [column for column in raw_frame.columns if column != target_column]
            for feature_name in feature_columns:
                raw_frame[feature_name] = raw_frame[feature_name].fillna(
                    raw_frame[feature_name].median()
                )
            raw_frame = raw_frame.dropna(subset=[target_column])

        feature_columns = [column for column in raw_frame.columns if column != target_column]
        X_frame = raw_frame[feature_columns].astype(float)
        y_array = raw_frame[target_column].astype(float).to_numpy()
        X_array = X_frame.to_numpy(dtype=float)

        # Разделение 60/20/20: тестовая часть отделяется первой, затем validation.
        X_train_full, X_temp, y_train_full, y_temp = train_test_split(
            X_array, y_array, test_size=0.40, random_state=42
        )
        X_val_full, X_test_full, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.50, random_state=42
        )

        # StandardScaler обучается только на train — утечки информации нет.
        standard_scaler = StandardScaler()
        X_train_scaled_full = standard_scaler.fit_transform(X_train_full)
        X_val_scaled_full = standard_scaler.transform(X_val_full)
        X_test_scaled_full = standard_scaler.transform(X_test_full)

        # Интерсепт добавляется внутри пользовательской модели.
        X_train_raw_design = np.column_stack(
            [np.ones(X_train_full.shape[0]), X_train_full]
        )
        X_val_raw_design = np.column_stack([np.ones(X_val_full.shape[0]), X_val_full])
        X_test_raw_design = np.column_stack([np.ones(X_test_full.shape[0]), X_test_full])

        X_train_scaled_design = np.column_stack(
            [np.ones(X_train_scaled_full.shape[0]), X_train_scaled_full]
        )
        X_val_scaled_design = np.column_stack(
            [np.ones(X_val_scaled_full.shape[0]), X_val_scaled_full]
        )
        X_test_scaled_design = np.column_stack(
            [np.ones(X_test_scaled_full.shape[0]), X_test_scaled_full]
        )

        data_versions = {
            "Без масштабирования": {
                # В модель передаются только признаки; интерсепт модель добавляет сама.
                "X_train": X_train_full,
                "X_val": X_val_full,
                "X_test": X_test_full,
                # Дизайн-матрица нужна отдельно для оценки спектрального шага и κ(H).
                "X_train_design": X_train_raw_design,
                "X_train_features": X_train_full,
                "X_val_features": X_val_full,
                "X_test_features": X_test_full,
            },
            "StandardScaler": {
                "X_train": X_train_scaled_full,
                "X_val": X_val_scaled_full,
                "X_test": X_test_scaled_full,
                "X_train_design": X_train_scaled_design,
                "X_train_features": X_train_scaled_full,
                "X_val_features": X_val_scaled_full,
                "X_test_features": X_test_scaled_full,
            },
        }

        split_table = pd.DataFrame(
            {
                "Часть": ["Train", "Validation", "Test", "Всего"],
                "Объекты": [
                    len(y_train_full), len(y_val), len(y_test),
                    len(y_train_full) + len(y_val) + len(y_test),
                ],
                "Доля, %": [60, 20, 20, 100],
            }
        )
        feature_description = pd.DataFrame(
            {
                "Признак": feature_columns,
                "Смысл": [
                    "Медианный доход жителей района (в десятках тысяч долларов)",
                    "Средний возраст домов в районе",
                    "Среднее количество комнат в домохозяйстве",
                    "Среднее количество спален в домохозяйстве",
                    "Численность населения района",
                    "Среднее количество жителей на домохозяйство",
                    "Географическая широта района",
                    "Географическая долгота района",
                ],
            }
        )
        descriptive_stats = X_frame.describe().T
        descriptive_stats["Пропусков"] = X_frame.isna().sum()

        add_section(
            "2.1. Подготовка набора данных",
            "<p><b>Датасет:</b> California Housing из библиотеки scikit-learn. "
            "Он содержит сведения о переписных районах Калифорнии по данным переписи 1990 года. "
            "Одна строка описывает район (census block group), а не отдельный дом.</p>"
            f"<p><b>Размер исходной таблицы:</b> {original_rows:,} объектов и "
            f"{len(feature_columns)} числовых признаков плюс целевой столбец "
            f"<code>{target_column}</code>. После проверки осталось {len(raw_frame):,} объектов. "
            f"Пропусков до обработки: {missing_before}.</p>"
            "<p><b>Целевая переменная:</b> <code>MedHouseVal</code> — медианная стоимость жилья "
            "в районе в единицах 100 000 долларов. Например, значение 2.0 соответствует "
            "200 000 долларов. Значения целевой переменной в этом наборе ограничены сверху "
            "значением 5.0, что следует учитывать при интерпретации качества прогноза.</p>"
            + table_html(feature_description, "Назначение признаков")
            + table_html(split_table, "Разбиение данных")
            + table_html(descriptive_stats.round(4), "Описательные статистики исходных числовых признаков")
            + "<p><b>Предварительная обработка:</b> все признаки числовые; категориальных "
            "переменных нет. В стандартной версии датасета пропуски отсутствуют. На всякий "
            "случай код заменяет бесконечности на пропуски, заполняет пропуски в признаках "
            "медианами и удаляет строки только при отсутствующей целевой переменной. "
            "Данные разделены на train/validation/test в отношении 60/20/20. "
            "StandardScaler обучен только на train, а затем применён к validation и test. "
            "Целевая переменная не масштабировалась, поэтому RMSE остаётся в исходных единицах "
            "(сотни тысяч долларов).</p>"
            "<div class='note'><b>Почему две версии?</b> Первая сохраняет исходные значения "
            "признаков. Во второй числовые признаки стандартизированы: из каждого значения "
            "вычтено среднее train и результат разделён на стандартное отклонение train. "
            "Это позволяет отдельно проверить влияние масштаба признаков на градиентное обучение.</div>"
        )

        # --------------------------------------------------------------
        # 2.2–2.5. Архитектура, функционалы ошибки и оптимизаторы
        # --------------------------------------------------------------
        class BaseLoss:
            """Общий интерфейс функционала ошибки."""

            name = "BaseLoss"

            def value_and_gradient(self, design_matrix, target_values, weights):
                raise NotImplementedError

            def hessian(self, design_matrix, target_values, weights):
                raise NotImplementedError

        class MSELoss(BaseLoss):
            name = "MSE"

            def value_and_gradient(self, design_matrix, target_values, weights):
                residual = design_matrix @ weights - target_values
                value = float(np.mean(residual ** 2))
                gradient = (2.0 / len(target_values)) * (design_matrix.T @ residual)
                return value, gradient

            def hessian(self, design_matrix, target_values, weights):
                return (2.0 / len(target_values)) * (design_matrix.T @ design_matrix)

        class MAELoss(BaseLoss):
            name = "MAE"

            def value_and_gradient(self, design_matrix, target_values, weights):
                residual = design_matrix @ weights - target_values
                value = float(np.mean(np.abs(residual)))
                # sign(0)=0 выбирает один из допустимых субградиентов.
                gradient = (1.0 / len(target_values)) * (
                    design_matrix.T @ np.sign(residual)
                )
                return value, gradient

            def hessian(self, design_matrix, target_values, weights):
                # Классический гессиан MAE в общем случае не определён.
                return None

        class HuberLoss(BaseLoss):
            name = "Huber"

            def __init__(self, delta=0.5):
                self.delta = float(delta)

            def value_and_gradient(self, design_matrix, target_values, weights):
                residual = design_matrix @ weights - target_values
                absolute_residual = np.abs(residual)
                inside = absolute_residual <= self.delta
                losses = np.where(
                    inside,
                    0.5 * residual ** 2,
                    self.delta * (absolute_residual - 0.5 * self.delta),
                )
                clipped_residual = np.clip(residual, -self.delta, self.delta)
                gradient = (1.0 / len(target_values)) * (
                    design_matrix.T @ clipped_residual
                )
                return float(np.mean(losses)), gradient

            def hessian(self, design_matrix, target_values, weights):
                residual = design_matrix @ weights - target_values
                absolute_residual = np.abs(residual)
                # На границе |r_i| = delta вторая производная не существует.
                if np.any(np.isclose(absolute_residual, self.delta, rtol=0.0, atol=1e-12)):
                    return None
                inside = (absolute_residual < self.delta).astype(float)
                weighted_design = design_matrix * inside[:, None]
                return (1.0 / len(target_values)) * (
                    design_matrix.T @ weighted_design
                )

        class BaseOptimizer:
            """Общий интерфейс оптимизатора; функционал ошибки передаётся отдельно."""

            name = "BaseOptimizer"

            def __init__(self, learning_rate, max_iter, tolerance, condition_interval=20):
                self.learning_rate = float(learning_rate)
                self.max_iter = int(max_iter)
                self.tolerance = float(tolerance)
                self.condition_interval = int(condition_interval)

            def initial_state(self, number_of_parameters):
                return {}

            def update(self, weights, gradient, state, iteration):
                raise NotImplementedError

            @staticmethod
            def condition_number(hessian_matrix):
                if hessian_matrix is None:
                    return np.nan
                try:
                    eigenvalues = np.linalg.eigvalsh(hessian_matrix)
                except np.linalg.LinAlgError:
                    return np.nan
                if not np.all(np.isfinite(eigenvalues)):
                    return np.nan
                largest = float(np.max(eigenvalues))
                smallest = float(np.min(eigenvalues))
                if largest < -1e-10:
                    return np.nan
                numerical_zero = max(1e-14, abs(largest) * 1e-12)
                if smallest <= numerical_zero:
                    return np.inf
                return largest / smallest

            def optimize(self, loss_function, design_matrix, target_values):
                weights = np.zeros(design_matrix.shape[1], dtype=float)
                state = self.initial_state(len(weights))
                history = {"loss": [], "grad_norm": [], "condition": []}
                convergence_status = "Не достигнут критерий сходимости за max_iter"

                for iteration in range(self.max_iter + 1):
                    current_loss, current_gradient = loss_function.value_and_gradient(
                        design_matrix, target_values, weights
                    )
                    gradient_norm = float(np.linalg.norm(current_gradient, ord=2))

                    history["loss"].append(current_loss)
                    history["grad_norm"].append(gradient_norm)

                    if iteration % self.condition_interval == 0 or iteration == self.max_iter:
                        if isinstance(loss_function, MAELoss):
                            current_condition = np.nan
                        else:
                            current_hessian = loss_function.hessian(
                                design_matrix, target_values, weights
                            )
                            current_condition = self.condition_number(current_hessian)
                    else:
                        current_condition = np.nan
                    history["condition"].append(current_condition)

                    if not np.isfinite(current_loss) or not np.isfinite(gradient_norm):
                        convergence_status = "Остановлено: возникли NaN/inf"
                        break
                    if gradient_norm < self.tolerance:
                        convergence_status = "Критерий сходимости достигнут"
                        break
                    if iteration == self.max_iter:
                        break

                    weights = self.update(weights, current_gradient, state, iteration + 1)
                    if not np.all(np.isfinite(weights)):
                        convergence_status = "Остановлено: параметры стали NaN/inf"
                        break

                history["status"] = convergence_status
                history["iterations"] = len(history["loss"]) - 1
                return weights, history

        class GDOptimizer(BaseOptimizer):
            name = "GD"

            def update(self, weights, gradient, state, iteration):
                return weights - self.learning_rate * gradient

        class MomentumOptimizer(BaseOptimizer):
            name = "Momentum"

            def __init__(self, *args, beta=0.9, **kwargs):
                super().__init__(*args, **kwargs)
                self.beta = float(beta)

            def initial_state(self, number_of_parameters):
                return {"velocity": np.zeros(number_of_parameters, dtype=float)}

            def update(self, weights, gradient, state, iteration):
                state["velocity"] = self.beta * state["velocity"] + gradient
                return weights - self.learning_rate * state["velocity"]

        class AdamOptimizer(BaseOptimizer):
            name = "Adam"

            def __init__(self, *args, beta1=0.9, beta2=0.999, adam_epsilon=1e-8, **kwargs):
                super().__init__(*args, **kwargs)
                self.beta1 = float(beta1)
                self.beta2 = float(beta2)
                self.adam_epsilon = float(adam_epsilon)

            def initial_state(self, number_of_parameters):
                return {
                    "first_moment": np.zeros(number_of_parameters, dtype=float),
                    "second_moment": np.zeros(number_of_parameters, dtype=float),
                    "step": 0,
                }

            def update(self, weights, gradient, state, iteration):
                state["step"] += 1
                step_number = state["step"]
                state["first_moment"] = (
                    self.beta1 * state["first_moment"] + (1.0 - self.beta1) * gradient
                )
                state["second_moment"] = (
                    self.beta2 * state["second_moment"] + (1.0 - self.beta2) * gradient ** 2
                )
                corrected_first = state["first_moment"] / (1.0 - self.beta1 ** step_number)
                corrected_second = state["second_moment"] / (1.0 - self.beta2 ** step_number)
                return weights - self.learning_rate * corrected_first / (
                    np.sqrt(corrected_second) + self.adam_epsilon
                )

        class LinearRegressionCustom:
            """Линейная регрессия с обучением выбранным функционалом и оптимизатором."""

            def __init__(self, loss_function, optimizer_class, learning_rate,
                         max_iter=600, tolerance=1e-6, optimizer_options=None):
                self.loss_function = loss_function
                self.optimizer_class = optimizer_class
                self.learning_rate = float(learning_rate)
                self.max_iter = int(max_iter)
                self.tolerance = float(tolerance)
                self.optimizer_options = optimizer_options or {}
                self.weights = None
                self.history = None

            def fit(self, X_values, y_values):
                design = np.column_stack([np.ones(len(X_values)), X_values])
                optimizer = self.optimizer_class(
                    learning_rate=self.learning_rate,
                    max_iter=self.max_iter,
                    tolerance=self.tolerance,
                    condition_interval=20,
                    **self.optimizer_options,
                )
                self.weights, self.history = optimizer.optimize(
                    self.loss_function, design, np.asarray(y_values, dtype=float)
                )
                return self

            def predict(self, X_values):
                if self.weights is None:
                    raise RuntimeError("Сначала вызовите fit().")
                design = np.column_stack([np.ones(len(X_values)), X_values])
                return design @ self.weights

        add_section(
            "2.2. Архитектура программной реализации",
            "<p>Программа разделена на независимые компоненты. Базовый класс "
            "<code>BaseLoss</code> задаёт общий интерфейс функционалов ошибки "
            "(значение, градиент и гессиан). От него наследуются MSE, MAE и Huber. "
            "Базовый класс <code>BaseOptimizer</code> задаёт общий цикл оптимизации, "
            "критерий остановки и сохранение истории. От него наследуются GD, Momentum "
            "и Adam. Класс <code>LinearRegressionCustom</code> соединяет выбранный "
            "функционал и оптимизатор, реализует <code>fit</code> и <code>predict</code>.</p>"
            "<p>Таким образом, функционал ошибки можно заменить независимо от метода "
            "оптимизации. Свободный коэффициент учитывается добавлением единичного "
            "столбца к матрице признаков.</p>"
            + table_html(
                pd.DataFrame(
                    {
                        "Компонент": [
                            "BaseLoss", "MSELoss / MAELoss / HuberLoss",
                            "BaseOptimizer", "GD / Momentum / Adam", "LinearRegressionCustom",
                        ],
                        "Назначение": [
                            "Интерфейс функционала ошибки",
                            "Конкретные формулы ошибки, градиента и гессиана",
                            "Общий цикл градиентной оптимизации",
                            "Правила обновления параметров",
                            "Обучение модели и получение прогнозов",
                        ],
                    }
                ),
                "Компоненты реализации",
            ),
        )

        add_markdown(
            r"""
    ## 2.3. Реализация линейной регрессионной модели

    Используется линейная модель

    \[
    \widehat{y}=Xw,
    \]

    где в матрицу \(X\) добавлен первый столбец из единиц, поэтому свободный коэффициент входит в вектор параметров \(w\). Класс `LinearRegressionCustom` реализует методы `fit(X, y)` и `predict(X)`. Обучение выполняется выбранной парой «функционал ошибки + оптимизатор».
    """
        )

        HUBER_DELTA = 0.5
        add_markdown(
            rf"""
    ## 2.4. Выбор и анализ функционалов ошибки

    Обозначим \(X\in\mathbb{{R}}^{{n\times d}}\) — матрицу признаков с добавленным столбцом единиц, \(y\in\mathbb{{R}}^n\) — вектор ответов, \(w\in\mathbb{{R}}^d\) — параметры модели, \(r=Xw-y\) — вектор невязок.

    ### 1. Среднеквадратичная ошибка (MSE)

    \[
    Q_{{MSE}}(w)=\frac{{1}}{{n}}\|Xw-y\|_2^2=\frac{{1}}{{n}}r^Tr.
    \]

    \[
    \nabla Q_{{MSE}}(w)=\frac{{2}}{{n}}X^T(Xw-y),\qquad
    H_{{MSE}}(w)=\nabla^2Q_{{MSE}}(w)=\frac{{2}}{{n}}X^TX.
    \]

    Градиент и гессиан существуют при всех \(w\). Гессиан постоянен и не зависит от параметров модели.

    ### 2. Средняя абсолютная ошибка (MAE)

    \[
    Q_{{MAE}}(w)=\frac{{1}}{{n}}\sum_{{i=1}}^n|r_i|.
    \]

    В точках, где все \(r_i\ne0\), градиент имеет вид

    \[
    \nabla Q_{{MAE}}(w)=\frac{{1}}{{n}}X^T\operatorname{{sign}}(Xw-y).
    \]

    Если некоторый \(r_i=0\), классический градиент не существует; вместо него используется субградиент, где соответствующая компонента знака может принимать любое значение из \([-1,1]\). Гессиан равен нулю почти всюду, но в точках \(r_i=0\) классическая вторая производная не определена. Поэтому число обусловленности для MAE по классическому гессиану не рассчитывается.

    ### 3. Функционал Хьюбера (Huber)

    Используется параметр \(\delta={HUBER_DELTA}\) в единицах целевой переменной:

    \[
    \ell_\delta(r)=\begin{{cases}}\frac{{1}}{{2}}r^2,&|r|\le\delta,\\
    \delta(|r|-\frac{{1}}{{2}}\delta),&|r|>\delta.\end{{cases}}
    \]

    \[
    Q_\delta(w)=\frac{{1}}{{n}}\sum_{{i=1}}^n\ell_\delta(r_i),\qquad
    \nabla Q_\delta(w)=\frac{{1}}{{n}}X^T\psi_\delta(r),
    \]

    где \(\psi_\delta(r_i)=r_i\) при \(|r_i|<\delta\), иначе \(\delta\operatorname{{sign}}(r_i)\).

    \[
    H_\delta(w)=\nabla^2Q_\delta(w)=\frac{{1}}{{n}}X^TDX,
    \quad D_{{ii}}=\begin{{cases}}1,&|r_i|<\delta,\\0,&|r_i|>\delta.\end{{cases}}
    \]

    Первая производная существует и непрерывна при всех \(r_i\). Вторая производная не существует на границе \(|r_i|=\delta\); внутри и снаружи этой границы гессиан задаётся указанной формулой.

    **Вывод:** MSE гладкий и имеет постоянный гессиан; MAE устойчив к большим ошибкам, но негладкий; Huber сочетает квадратичную область для малых невязок и линейный штраф для больших невязок.
    """
        )

        add_section(
            "2.5. Реализация методов оптимизации",
            "<p>Реализованы три метода, перечисленные в методичке: обычный градиентный спуск "
            "(GD), градиентный спуск с импульсом (Momentum) и Adam. Все методы получают "
            "градиент через общий интерфейс функционала ошибки, поэтому их код не зависит "
            "от того, используется MSE, MAE или Huber.</p>"
            "<ul>"
            "<li><b>GD:</b> <code>w(k+1) = w(k) − η∇Q(w(k))</code>.</li>"
            "<li><b>Momentum:</b> накапливает экспоненциально сглаженное направление предыдущих градиентов; используется β = 0.9.</li>"
            "<li><b>Adam:</b> использует первые и вторые экспоненциальные моменты градиента; β₁ = 0.9, β₂ = 0.999.</li>"
            "</ul>"
            "<p>На каждом шаге сохраняются значение функционала, норма полного градиента и, "
            "с заданным интервалом, число обусловленности гессиана. Для всех экспериментов "
            "используется одинаковая точность ε = 10⁻⁶.</p>"
        )

        # --------------------------------------------------------------
        # 2.6. Подбор гиперпараметров и обучение на raw/scaled
        # --------------------------------------------------------------
        TOLERANCE = 1e-6
        FINAL_MAX_ITER = 600
        SEARCH_MAX_ITER = 140
        HUBER_LOSS = HuberLoss(delta=HUBER_DELTA)
        loss_functions = {
            "MSE": MSELoss(),
            "MAE": MAELoss(),
            "Huber": HUBER_LOSS,
        }
        optimizer_classes = {
            "GD": GDOptimizer,
            "Momentum": MomentumOptimizer,
            "Adam": AdamOptimizer,
        }

        rng = np.random.default_rng(42)
        train_search_indices = rng.choice(
            len(y_train_full), size=min(3500, len(y_train_full)), replace=False
        )
        val_search_indices = rng.choice(
            len(y_val), size=min(1200, len(y_val)), replace=False
        )

        def learning_rate_candidates(design_matrix, optimizer_name):
            hessian_mse = (2.0 / len(design_matrix)) * (
                design_matrix.T @ design_matrix
            )
            largest_eigenvalue = float(np.linalg.eigvalsh(hessian_mse)[-1])
            safe_base = 1.0 / max(largest_eigenvalue, 1e-12)
            if optimizer_name == "GD":
                return [safe_base * factor for factor in (0.10, 0.30, 0.70)]
            if optimizer_name == "Momentum":
                return [safe_base * factor for factor in (0.03, 0.10, 0.30)]
            # Для Adam используются отдельные сетки: адаптивное обновление
            # параметров позволяет использовать более привычные шаги на scaled.
            if np.std(design_matrix[:, 1:]) > 5.0:
                return [1e-7, 3e-7, 1e-6]
            return [1e-3, 3e-3, 1e-2]

        def tune_learning_rate(loss_function, optimizer_name, optimizer_class,
                               X_train_part, y_train_part, X_val_part, y_val_part,
                               candidate_rates):
            best_result = None
            for candidate_rate in candidate_rates:
                try:
                    candidate_model = LinearRegressionCustom(
                        loss_function,
                        optimizer_class,
                        learning_rate=candidate_rate,
                        max_iter=SEARCH_MAX_ITER,
                        tolerance=TOLERANCE,
                    )
                    candidate_model.fit(X_train_part, y_train_part)
                    predicted_validation = candidate_model.predict(X_val_part)
                    current_rmse = rmse(y_val_part, predicted_validation)
                    if np.isfinite(current_rmse) and (
                        best_result is None or current_rmse < best_result[0]
                    ):
                        best_result = (current_rmse, candidate_rate)
                except (FloatingPointError, ValueError, np.linalg.LinAlgError):
                    continue
            if best_result is None:
                raise RuntimeError(
                    f"Не удалось подобрать шаг обучения для {loss_function.name}/{optimizer_name}. "
                    "Попробуйте расширить сетку learning rate."
                )
            return best_result[1], best_result[0]

        custom_results = {}
        custom_rows = []
        for version_name, version_data in data_versions.items():
            X_train_version = version_data["X_train"]
            X_val_version = version_data["X_val"]
            X_test_version = version_data["X_test"]
            X_train_search = X_train_version[train_search_indices]
            y_train_search = y_train_full[train_search_indices]
            X_val_search = X_val_version[val_search_indices]
            y_val_search = y_val[val_search_indices]

            for loss_name, loss_function in loss_functions.items():
                for optimizer_name, optimizer_class in optimizer_classes.items():
                    rates = learning_rate_candidates(
                        version_data["X_train_design"], optimizer_name
                    )
                    chosen_rate, search_val_rmse = tune_learning_rate(
                        loss_function,
                        optimizer_name,
                        optimizer_class,
                        X_train_search,
                        y_train_search,
                        X_val_search,
                        y_val_search,
                        rates,
                    )

                    final_model = LinearRegressionCustom(
                        loss_function,
                        optimizer_class,
                        learning_rate=chosen_rate,
                        max_iter=FINAL_MAX_ITER,
                        tolerance=TOLERANCE,
                    )
                    final_model.fit(X_train_version, y_train_full)
                    predicted_validation = final_model.predict(X_val_version)
                    predicted_test = final_model.predict(X_test_version)
                    validation_rmse = rmse(y_val, predicted_validation)
                    test_rmse = rmse(y_test, predicted_test)
                    test_mae = float(mean_absolute_error(y_test, predicted_test))
                    result_key = (version_name, loss_name, optimizer_name)
                    custom_results[result_key] = {
                        "model": final_model,
                        "history": final_model.history,
                        "learning_rate": chosen_rate,
                        "search_val_rmse": search_val_rmse,
                        "val_rmse": validation_rmse,
                        "test_rmse": test_rmse,
                        "test_mae": test_mae,
                    }
                    custom_rows.append(
                        {
                            "Версия данных": version_name,
                            "Функционал": loss_name,
                            "Оптимизатор": optimizer_name,
                            "Лучший шаг": chosen_rate,
                            "RMSE validation": validation_rmse,
                            "RMSE test": test_rmse,
                            "MAE test": test_mae,
                            "Итераций": final_model.history["iterations"],
                            "Норма градиента в конце": final_model.history["grad_norm"][-1],
                            "Статус": final_model.history["status"],
                        }
                    )

        custom_results_table = pd.DataFrame(custom_rows)
        raw_results_table = custom_results_table[
            custom_results_table["Версия данных"] == "Без масштабирования"
        ].copy()
        scaled_results_table = custom_results_table[
            custom_results_table["Версия данных"] == "StandardScaler"
        ].copy()

        baseline_prediction = np.full(len(y_test), float(np.mean(y_train_full)))
        baseline_rmse = rmse(y_test, baseline_prediction)

        add_section(
            "2.6. Обучение модели на немасштабированных данных",
            "<p>Сначала обучение выполнено на исходных числовых признаках без масштабирования. "
            "Использованы все три функционала (MSE, MAE, Huber) и три метода оптимизации "
            "(GD, Momentum, Adam). Для подбора шага применяется validation-выборка: "
            "перебираются три кандидата learning rate, после чего выбранный шаг используется "
            "при обучении на полной train-выборке. Для ускорения перебора гиперпараметров "
            "используется фиксированная подвыборка из train; итоговая модель обучается на всех "
            "тренировочных объектах.</p>"
            "<p><b>Критерий сходимости:</b> остановка, если евклидова норма полного градиента "
            f"становится меньше ε = {TOLERANCE:g}. Для всех запусков задан один и тот же критерий. "
            f"Максимальное число итераций итогового обучения — {FINAL_MAX_ITER}.</p>"
            + table_html(
                pd.DataFrame(
                    {
                        "Метод": ["GD", "Momentum", "Adam"],
                        "Сетка шага обучения": [
                            "0.10/L, 0.30/L, 0.70/L",
                            "0.03/L, 0.10/L, 0.30/L",
                            "для raw: 1e−7, 3e−7, 1e−6; для scaled: 1e−3, 3e−3, 1e−2",
                        ],
                        "Дополнительные параметры": [
                            "нет", "β = 0.9", "β₁ = 0.9, β₂ = 0.999, εAdam = 1e−8",
                        ],
                    }
                ),
                "Подбор гиперпараметров",
            )
            + table_html(raw_results_table.drop(columns=["Версия данных"]).round(7),
                         "Результаты пользовательских моделей на raw-данных")
            + f"<p><b>Baseline:</b> модель, всегда предсказывающая среднее значение y_train, "
            f"имеет RMSE на тесте {baseline_rmse:.5f} (в сотнях тысяч долларов).</p>"
        )

        # --------------------------------------------------------------
        # 2.6.3. Гессиан и обусловленность
        # --------------------------------------------------------------
        raw_mse_hessian = (2.0 / len(X_train_raw_design)) * (
            X_train_raw_design.T @ X_train_raw_design
        )
        scaled_mse_hessian = (2.0 / len(X_train_scaled_design)) * (
            X_train_scaled_design.T @ X_train_scaled_design
        )
        raw_mse_condition = BaseOptimizer.condition_number(raw_mse_hessian)
        scaled_mse_condition = BaseOptimizer.condition_number(scaled_mse_hessian)

        condition_summary = pd.DataFrame(
            {
                "Версия данных": ["Без масштабирования", "StandardScaler"],
                "κ(H) для MSE": [raw_mse_condition, scaled_mse_condition],
                "λmax(H)": [
                    float(np.linalg.eigvalsh(raw_mse_hessian)[-1]),
                    float(np.linalg.eigvalsh(scaled_mse_hessian)[-1]),
                ],
                "λmin(H)": [
                    float(np.linalg.eigvalsh(raw_mse_hessian)[0]),
                    float(np.linalg.eigvalsh(scaled_mse_hessian)[0]),
                ],
            }
        )
        add_section(
            "2.6.3. Оценка обусловленности задачи",
            "<p>Для MSE гессиан постоянен: H = 2XᵀX/n. Поэтому его число обусловленности "
            "не зависит от шага обучения и одинаково для всех оптимизаторов на одной версии "
            "данных. Для Huber гессиан зависит от текущих невязок: в него входят наблюдения, "
            "для которых |rᵢ| &lt; δ. Для MAE классический гессиан не определён в точках "
            "нулевой невязки, а почти всюду равен нулевой матрице; число обусловленности "
            "в этом случае не имеет содержательной интерпретации.</p>"
            + table_html(condition_summary, "Число обусловленности гессиана MSE")
            + "<p>В динамических графиках для Huber число обусловленности вычисляется с "
            "интервалом 20 итераций. Если минимальное собственное значение численно равно "
            "нулю, матрица отмечается как вырожденная и κ(H) принимается равным бесконечности.</p>"
        )

        # --------------------------------------------------------------
        # 2.6.4. Графики динамики оптимизации для raw и scaled
        # --------------------------------------------------------------
        def make_dynamics_figures(version_name):
            version_results = {
                (loss_name, optimizer_name): custom_results[(version_name, loss_name, optimizer_name)]
                for loss_name in loss_functions
                for optimizer_name in optimizer_classes
            }

            gradient_figure, gradient_axes = plt.subplots(1, 3, figsize=(16, 4))
            condition_figure, condition_axes = plt.subplots(1, 3, figsize=(16, 4))
            loss_figure, loss_axes = plt.subplots(1, 3, figsize=(16, 4))

            for current_axis, loss_name in zip(gradient_axes, loss_functions):
                for optimizer_name in optimizer_classes:
                    history = version_results[(loss_name, optimizer_name)]["history"]
                    gradient_values = np.maximum(
                        np.asarray(history["grad_norm"], dtype=float), 1e-16
                    )
                    current_axis.plot(gradient_values, label=optimizer_name, linewidth=1.2)
                current_axis.axhline(
                    TOLERANCE, color="red", linestyle="--", label="ε = 1e−6"
                )
                current_axis.set_yscale("log")
                current_axis.set_xlabel("Номер шага k")
                current_axis.set_ylabel("‖∇Q(w(k))‖₂")
                current_axis.set_title(loss_name)
                current_axis.grid(True, alpha=0.25)
                current_axis.legend(fontsize=8)

            for current_axis, loss_name in zip(condition_axes, loss_functions):
                for optimizer_name in optimizer_classes:
                    history = version_results[(loss_name, optimizer_name)]["history"]
                    condition_values = np.asarray(history["condition"], dtype=float)
                    valid_indices = np.where(np.isfinite(condition_values))[0]
                    if len(valid_indices):
                        current_axis.plot(
                            valid_indices,
                            condition_values[valid_indices],
                            marker="o",
                            markersize=2.5,
                            label=optimizer_name,
                            linewidth=1.1,
                        )
                    infinite_indices = np.where(np.isinf(condition_values))[0]
                    if len(infinite_indices):
                        current_axis.scatter(
                            infinite_indices,
                            np.full(len(infinite_indices), 1e12),
                            marker="x",
                            s=25,
                            label=f"{optimizer_name}: вырождено",
                        )
                current_axis.set_yscale("log")
                current_axis.set_xlabel("Номер шага k")
                current_axis.set_ylabel("κ(H)")
                current_axis.set_title(loss_name)
                current_axis.grid(True, alpha=0.25)
                if loss_name == "MAE":
                    current_axis.text(
                        0.5, 0.5,
                        "Классический гессиан MAE\nне определён в точках излома",
                        transform=current_axis.transAxes,
                        ha="center", va="center", fontsize=9,
                    )
                else:
                    current_axis.legend(fontsize=7)

            for current_axis, loss_name in zip(loss_axes, loss_functions):
                for optimizer_name in optimizer_classes:
                    history = version_results[(loss_name, optimizer_name)]["history"]
                    loss_values = np.asarray(history["loss"], dtype=float)
                    current_axis.plot(loss_values, label=optimizer_name, linewidth=1.2)
                current_axis.set_xlabel("Номер шага k")
                current_axis.set_ylabel("Q(w(k))")
                current_axis.set_title(loss_name)
                current_axis.grid(True, alpha=0.25)
                current_axis.legend(fontsize=8)

            gradient_figure.suptitle(f"Норма полного градиента — {version_name}")
            condition_figure.suptitle(f"Обусловленность гессиана — {version_name}")
            loss_figure.suptitle(f"Значение функционала ошибки — {version_name}")
            gradient_figure.tight_layout()
            condition_figure.tight_layout()
            loss_figure.tight_layout()

            return (
                figure_html(gradient_figure, f"Норма градиента, {version_name}"),
                figure_html(condition_figure, f"Обусловленность, {version_name}"),
                figure_html(loss_figure, f"Функционал ошибки, {version_name}"),
            )

        raw_gradient_chart, raw_condition_chart, raw_loss_chart = make_dynamics_figures(
            "Без масштабирования"
        )
        add_section(
            "2.6.4. Исследование динамики оптимизации на немасштабированных данных",
            "<p>На графиках показаны: норма полного градиента, число обусловленности "
            "гессиана и значение функционала ошибки в зависимости от номера итерации. "
            "Красная пунктирная линия на графике градиента соответствует ε = 10⁻⁶. "
            "Для MAE график обусловленности не содержит кривых, поскольку классический "
            "гессиан этого функционала не определён в точках излома.</p>"
            + raw_gradient_chart + raw_condition_chart + raw_loss_chart
            + table_html(raw_results_table[["Функционал", "Оптимизатор", "Лучший шаг",
                                            "RMSE test", "Норма градиента в конце", "Статус"]].round(7),
                         "Сходимость и качество raw-моделей")
        )

        # --------------------------------------------------------------
        # 2.6.5. Качество на тестовой выборке
        # --------------------------------------------------------------
        best_raw_row = raw_results_table.loc[raw_results_table["RMSE test"].idxmin()]
        raw_best_rmse = float(best_raw_row["RMSE test"])
        add_section(
            "2.6.5. Оценка качества модели",
            "<p>Итоговое качество оценивается на тестовой выборке, которая не использовалась "
            "для подбора шага обучения. Основная метрика — RMSE; дополнительно приведена MAE. "
            "Чем меньше значение метрики, тем точнее прогноз.</p>"
            + table_html(
                raw_results_table[["Функционал", "Оптимизатор", "Лучший шаг",
                                   "RMSE validation", "RMSE test", "MAE test", "Статус"]].round(6),
                "Все пользовательские модели — raw",
            )
            + f"<p><b>Лучший raw-вариант:</b> {html.escape(str(best_raw_row['Функционал']))} + "
            f"{html.escape(str(best_raw_row['Оптимизатор']))}; test RMSE = {raw_best_rmse:.5f}. "
            f"Baseline по среднему значению: {baseline_rmse:.5f}.</p>"
            + "<p>Если норма градиента остаётся выше ε, это не означает автоматически, что "
            "модель бесполезна: это означает, что заданный критерий точной сходимости "
            "не был достигнут за установленное количество итераций. Сравнение RMSE с baseline "
            "показывает, извлекла ли модель полезный сигнал из признаков.</p>"
        )

        # --------------------------------------------------------------
        # 2.7. Библиотечные аналоги scikit-learn
        # --------------------------------------------------------------
        sklearn_library_rows = []
        sklearn_library_results = {}
        huber_sgd_rate_grid = {
            "Без масштабирования": [1e-8, 1e-7, 1e-6],
            "StandardScaler": [1e-4, 1e-3, 1e-2],
        }
        sklearn_search_indices = rng.choice(
            len(y_train_full), size=min(2500, len(y_train_full)), replace=False
        )
        sklearn_validation_indices = rng.choice(
            len(y_val), size=min(1000, len(y_val)), replace=False
        )

        for version_name, version_data in data_versions.items():
            X_train_features = version_data["X_train_features"]
            X_val_features = version_data["X_val_features"]
            X_test_features = version_data["X_test_features"]
            X_train_library_search = X_train_features[sklearn_search_indices]
            y_train_library_search = y_train_full[sklearn_search_indices]
            X_val_library_search = X_val_features[sklearn_validation_indices]
            y_val_library_search = y_val[sklearn_validation_indices]

            # MSE: точное решение задачи наименьших квадратов без регуляризации.
            mse_library = LinearRegression(fit_intercept=True)
            mse_library.fit(X_train_features, y_train_full)
            mse_validation = rmse(y_val, mse_library.predict(X_val_features))
            mse_test = rmse(y_test, mse_library.predict(X_test_features))
            sklearn_library_results[(version_name, "MSE")] = mse_test
            sklearn_library_rows.append(
                {
                    "Версия данных": version_name,
                    "Функционал": "MSE",
                    "Модель sklearn": "LinearRegression",
                    "Гиперпараметры": "fit_intercept=True; без регуляризации",
                    "RMSE validation": mse_validation,
                    "RMSE test": mse_test,
                }
            )

            # MAE: медианная квантильная регрессия при tau=0.5.
            # Pinball loss при tau=0.5 равен 0.5*|r| и имеет тот же минимум, что MAE.
            mae_library = QuantileRegressor(
                quantile=0.5, alpha=0.0, solver="highs", fit_intercept=True
            )
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=ConvergenceWarning)
                    mae_library.fit(X_train_features, y_train_full)
                mae_validation = rmse(y_val, mae_library.predict(X_val_features))
                mae_test = rmse(y_test, mae_library.predict(X_test_features))
                mae_status = "Успешно"
            except Exception as mae_error:
                mae_validation = np.nan
                mae_test = np.nan
                mae_status = f"Ошибка: {mae_error}"
            sklearn_library_results[(version_name, "MAE")] = mae_test
            sklearn_library_rows.append(
                {
                    "Версия данных": version_name,
                    "Функционал": "MAE",
                    "Модель sklearn": "QuantileRegressor (τ=0.5)",
                    "Гиперпараметры": "alpha=0; без L1-регуляризации",
                    "RMSE validation": mae_validation,
                    "RMSE test": mae_test,
                    "Статус": mae_status,
                }
            )

            # Huber: SGDRegressor с Huber-loss, penalty=None и тем же delta.
            # Шаг выбирается по validation; для ускорения настройки используется train-подвыборка.
            best_huber_candidate = None
            for huber_rate in huber_sgd_rate_grid[version_name]:
                try:
                    huber_candidate = SGDRegressor(
                        loss="huber",
                        epsilon=HUBER_DELTA,
                        penalty=None,
                        learning_rate="constant",
                        eta0=huber_rate,
                        max_iter=120,
                        tol=None,
                        random_state=42,
                        shuffle=True,
                        fit_intercept=True,
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=ConvergenceWarning)
                        huber_candidate.fit(X_train_library_search, y_train_library_search)
                    candidate_validation_rmse = rmse(
                        y_val_library_search,
                        huber_candidate.predict(X_val_library_search),
                    )
                    if np.isfinite(candidate_validation_rmse) and (
                        best_huber_candidate is None
                        or candidate_validation_rmse < best_huber_candidate[0]
                    ):
                        best_huber_candidate = (
                            candidate_validation_rmse, huber_rate
                        )
                except Exception:
                    continue

            if best_huber_candidate is None:
                huber_validation = np.nan
                huber_test = np.nan
                selected_huber_rate = np.nan
                huber_status = "Не удалось подобрать шаг"
            else:
                selected_huber_rate = best_huber_candidate[1]
                huber_library = SGDRegressor(
                    loss="huber",
                    epsilon=HUBER_DELTA,
                    penalty=None,
                    learning_rate="constant",
                    eta0=selected_huber_rate,
                    max_iter=400,
                    tol=None,
                    random_state=42,
                    shuffle=True,
                    fit_intercept=True,
                )
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=ConvergenceWarning)
                        huber_library.fit(X_train_features, y_train_full)
                    huber_validation = rmse(y_val, huber_library.predict(X_val_features))
                    huber_test = rmse(y_test, huber_library.predict(X_test_features))
                    huber_status = "Обучено"
                except Exception as huber_error:
                    huber_validation = np.nan
                    huber_test = np.nan
                    huber_status = f"Ошибка: {huber_error}"

            sklearn_library_results[(version_name, "Huber")] = huber_test
            sklearn_library_rows.append(
                {
                    "Версия данных": version_name,
                    "Функционал": "Huber",
                    "Модель sklearn": "SGDRegressor(loss='huber')",
                    "Гиперпараметры": f"epsilon={HUBER_DELTA}; penalty=None; eta0={selected_huber_rate}",
                    "RMSE validation": huber_validation,
                    "RMSE test": huber_test,
                    "Статус": huber_status,
                }
            )

        sklearn_results_table = pd.DataFrame(sklearn_library_rows)
        add_section(
            "2.7. Сравнение с моделями библиотеки scikit-learn",
            "<p>Для MSE использована <code>LinearRegression</code> — решение задачи "
            "наименьших квадратов без регуляризации. Для MAE использована "
            "<code>QuantileRegressor(quantile=0.5, alpha=0)</code>: функция pinball loss "
            "при квантиле 0.5 равна половине абсолютной ошибки и имеет тот же оптимум, "
            "что и MAE. Для Huber использована <code>SGDRegressor(loss='huber')</code> "
            "с <code>penalty=None</code> и тем же порогом δ; шаг обучения подбирается по "
            "validation-выборке.</p>"
            + table_html(sklearn_results_table.round(6), "Результаты scikit-learn на raw и scaled")
            + "<p><b>Ограничение сравнения:</b> <code>LinearRegression</code> решает MSE "
            "аналитически, <code>QuantileRegressor</code> использует линейное программирование, "
            "а библиотечный Huber обучается стохастическим градиентным спуском. Поэтому "
            "различия времени и траектории обучения ожидаемы. Сравнение качества проводится "
            "по одной и той же тестовой выборке и метрике RMSE.</p>"
        )

        # --------------------------------------------------------------
        # 2.8. Повторный эксперимент на масштабированных данных
        # --------------------------------------------------------------
        scaled_gradient_chart, scaled_condition_chart, scaled_loss_chart = make_dynamics_figures(
            "StandardScaler"
        )
        add_section(
            "2.8. Сравнение результатов до и после масштабирования",
            "<p>Эксперимент полностью повторён на StandardScaler-версии признаков. "
            "Средние и стандартные отклонения для масштабирования вычислялись только "
            "на train-части; validation и test не участвовали в настройке преобразования. "
            "Целевая переменная не масштабировалась.</p>"
            + scaled_gradient_chart + scaled_condition_chart + scaled_loss_chart
            + table_html(
                scaled_results_table[["Функционал", "Оптимизатор", "Лучший шаг",
                                      "RMSE validation", "RMSE test", "MAE test", "Статус"]].round(6),
                "Пользовательские модели на масштабированных данных",
            )
        )

        comparison_rows = []
        for loss_name in loss_functions:
            for optimizer_name in optimizer_classes:
                raw_result = custom_results[("Без масштабирования", loss_name, optimizer_name)]
                scaled_result = custom_results[("StandardScaler", loss_name, optimizer_name)]
                raw_value = raw_result["test_rmse"]
                scaled_value = scaled_result["test_rmse"]
                difference = raw_value - scaled_value
                improvement_percent = (
                    100.0 * difference / raw_value if raw_value != 0 else np.nan
                )
                comparison_rows.append(
                    {
                        "Функционал": loss_name,
                        "Оптимизатор": optimizer_name,
                        "RMSE raw": raw_value,
                        "RMSE scaled": scaled_value,
                        "Разница raw-scaled": difference,
                        "Улучшение, %": improvement_percent,
                        "Итераций raw": raw_result["history"]["iterations"],
                        "Итераций scaled": scaled_result["history"]["iterations"],
                        "Сошёлся raw": raw_result["history"]["status"] == "Критерий сходимости достигнут",
                        "Сошёлся scaled": scaled_result["history"]["status"] == "Критерий сходимости достигнут",
                    }
                )
        scaling_comparison_table = pd.DataFrame(comparison_rows)

        raw_best = float(raw_results_table["RMSE test"].min())
        scaled_best = float(scaled_results_table["RMSE test"].min())
        raw_converged_count = int(
            raw_results_table["Статус"].eq("Критерий сходимости достигнут").sum()
        )
        scaled_converged_count = int(
            scaled_results_table["Статус"].eq("Критерий сходимости достигнут").sum()
        )
        if scaled_best < raw_best:
            scaling_quality_text = (
                f"Лучшая масштабированная модель дала меньшую тестовую RMSE "
                f"({scaled_best:.5f}), чем лучшая raw-модель ({raw_best:.5f})."
            )
        elif scaled_best > raw_best:
            scaling_quality_text = (
                f"В этом эксперименте лучшая raw-модель оказалась точнее "
                f"(RMSE {raw_best:.5f}) масштабированной (RMSE {scaled_best:.5f}). "
                "Это возможно: масштабирование обычно улучшает численные свойства "
                "оптимизации, но само по себе не гарантирует уменьшения тестовой ошибки."
            )
        else:
            scaling_quality_text = "Лучшие значения RMSE для двух версий данных совпали."

        comparison_figure, comparison_axis = plt.subplots(figsize=(11, 5))
        comparison_labels = [
            f"{row['Функционал']} / {row['Оптимизатор']}" for row in comparison_rows
        ]
        comparison_raw_values = [row["RMSE raw"] for row in comparison_rows]
        comparison_scaled_values = [row["RMSE scaled"] for row in comparison_rows]
        y_positions = np.arange(len(comparison_labels))
        comparison_axis.barh(
            y_positions - 0.18, comparison_raw_values, height=0.35, label="Raw"
        )
        comparison_axis.barh(
            y_positions + 0.18, comparison_scaled_values, height=0.35, label="StandardScaler"
        )
        comparison_axis.set_yticks(y_positions)
        comparison_axis.set_yticklabels(comparison_labels)
        comparison_axis.set_xlabel("Test RMSE")
        comparison_axis.set_title("Качество пользовательских моделей до и после масштабирования")
        comparison_axis.grid(True, axis="x", alpha=0.25)
        comparison_axis.legend()
        comparison_figure.tight_layout()

        add_section(
            "Сводное сравнение raw и scaled",
            figure_html(comparison_figure, "Сравнение RMSE до и после масштабирования")
            + table_html(scaling_comparison_table.round(6), "Сравнение всех пользовательских экспериментов")
            + f"<p>{html.escape(scaling_quality_text)}</p>"
            + f"<p>По критерию нормы градиента за {FINAL_MAX_ITER} итераций сходимость достигли "
            f"{raw_converged_count} из 9 raw-моделей и {scaled_converged_count} из 9 масштабированных моделей. "
            "Эти числа формируются автоматически по фактической истории обучения.</p>"
            + "<p>Масштабирование обычно снижает различия между характерными масштабами "
            "координат параметров и улучшает обусловленность гессиана. Это позволяет "
            "градиентным методам использовать более крупные шаги и, как правило, двигаться "
            "к минимуму стабильнее. Однако итоговая RMSE зависит также от данных, выбранного "
            "функционала, гиперпараметров и лимита итераций; поэтому вывод делается по "
            "полученным таблицам и графикам, а не задаётся заранее.</p>"
        )

        # --------------------------------------------------------------
        # Сохранение полученных таблиц и заключение
        # --------------------------------------------------------------
        try:
            output_directory = Path.cwd()
            custom_results_table.to_csv(
                output_directory / "california_housing_lab3_custom_results.csv",
                index=False,
                encoding="utf-8-sig",
            )
            sklearn_results_table.to_csv(
                output_directory / "california_housing_lab3_sklearn_results.csv",
                index=False,
                encoding="utf-8-sig",
            )
            scaling_comparison_table.to_csv(
                output_directory / "california_housing_lab3_scaling_comparison.csv",
                index=False,
                encoding="utf-8-sig",
            )
            output_message = (
                "Таблицы результатов сохранены в текущую рабочую папку: "
                "california_housing_lab3_custom_results.csv, "
                "california_housing_lab3_sklearn_results.csv и "
                "california_housing_lab3_scaling_comparison.csv."
            )
        except Exception as save_error:
            output_message = f"Не удалось сохранить CSV-файлы: {save_error}"

        best_all_custom = custom_results_table.loc[
            custom_results_table["RMSE test"].idxmin()
        ]
        add_section(
            "Заключение по лабораторной работе №3",
            "<p>В работе использован California Housing — набор для регрессии из "
            "20 640 наблюдений и 8 числовых признаков. Целевой признак MedHouseVal "
            "описывает медианную стоимость жилья в переписном районе.</p>"
            "<ol>"
            "<li>Подготовлены две версии признакового пространства: исходная и масштабированная StandardScaler.</li>"
            "<li>Разработана собственная линейная регрессионная модель с методами fit и predict.</li>"
            "<li>Реализованы MSE, MAE и Huber с градиентами и анализом гессианов.</li>"
            "<li>Реализованы GD, Momentum и Adam с общим интерфейсом.</li>"
            "<li>Подбор шага обучения выполнен по validation-выборке; итоговая оценка проведена на test.</li>"
            "<li>Исследованы нормы градиента, обусловленность гессиана и динамика функционала ошибки.</li>"
            "<li>Выполнено сравнение с LinearRegression, QuantileRegressor и SGDRegressor из scikit-learn.</li>"
            "<li>Сопоставлены результаты на немасштабированных и масштабированных признаках.</li>"
            "</ol>"
            + f"<p><b>Лучшее сочетание собственной модели:</b> "
            f"{html.escape(str(best_all_custom['Версия данных']))}, "
            f"{html.escape(str(best_all_custom['Функционал']))} + "
            f"{html.escape(str(best_all_custom['Оптимизатор']))}; "
            f"test RMSE = {float(best_all_custom['RMSE test']):.5f}.</p>"
            + f"<p>{html.escape(output_message)}</p>"
            + "<div class='note'><b>Как трактовать результат:</b> RMSE выражена в единицах "
            "MedHouseVal (сотни тысяч долларов). Например, RMSE 0.5 соответствует типичной "
            "ошибке порядка 50 000 долларов. В датасете целевая переменная ограничена "
            "сверху, поэтому прогнозы для самых дорогих районов имеют естественное ограничение.</div>"
        )

        return report_blocks
    mo.vstack(build_report())

    return


if __name__ == "__main__":
    app.run()
