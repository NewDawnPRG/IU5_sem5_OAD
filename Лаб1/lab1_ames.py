import marimo

__generated_with = "0.24.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    def build_report():
        import base64
        import html
        import io
        import urllib.request
        from pathlib import Path

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import scipy.stats as stats
        import seaborn as sns

        sns.set_theme(style="whitegrid")
        pd.set_option("display.max_columns", 100)

        # ---------- Вспомогательные функции оформления отчёта ----------
        sections = []

        def add_section(title, body=""):
            sections.append(
                f'<section><h2>{html.escape(str(title))}</h2>{body}</section>'
            )

        def table_html(data, title=None, max_rows=100):
            if not isinstance(data, pd.DataFrame):
                data = pd.DataFrame(data)
            if title:
                caption = f"<h3>{html.escape(str(title))}</h3>"
            else:
                caption = ""
            rendered = data.to_html(
                border=0,
                classes="data-table",
                escape=True,
                max_rows=max_rows,
                na_rep="—",
                float_format=lambda value: f"{value:,.2f}",
            )
            return caption + rendered

        def figure_html(figure, alt_text):
            buffer = io.BytesIO()
            figure.savefig(
                buffer,
                format="png",
                dpi=140,
                bbox_inches="tight",
                facecolor="white",
            )
            plt.close(figure)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            return (
                '<figure class="chart"><img '
                f'src="data:image/png;base64,{encoded}" '
                f'alt="{html.escape(str(alt_text))}"></figure>'
            )

        def format_top_categories(series, limit=5):
            counts = series.value_counts(dropna=False).head(limit)
            result = []
            for category, count in counts.items():
                category_name = "Пропуск" if pd.isna(category) else str(category)
                result.append(f"{category_name}: {int(count)}")
            return "; ".join(result)

        # ---------- Загрузка набора данных ----------
        data_url = (
            "https://raw.githubusercontent.com/INRIA/scikit-learn-mooc/"
            "main/datasets/house_prices.csv"
        )
        try:
            script_dir = Path(__file__).resolve().parent
        except NameError:
            script_dir = Path.cwd()

        candidate_paths = [
            script_dir / "data" / "house_prices.csv",
            script_dir.parent / "data" / "house_prices.csv",
            Path.cwd() / "data" / "house_prices.csv",
            Path.home() / "Downloads" / "lab1_ames_package" / "data" / "house_prices.csv",
        ]
        data_path = next((path for path in candidate_paths if path.exists()), None)

        if data_path is None:
            data_dir = script_dir / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            data_path = data_dir / "house_prices.csv"
            request = urllib.request.Request(
                data_url,
                headers={"User-Agent": "Mozilla/5.0 (AmesHousingLab/1.0)"},
            )
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    data_path.write_bytes(response.read())
            except Exception as exc:
                raise RuntimeError(
                    "Не удалось найти или скачать house_prices.csv. "
                    "Поместите файл в папку data рядом с lab1_ames_marimo.py. "
                    f"Источник для ручной загрузки: {data_url}. Причина: {exc}"
                ) from exc

        data_dir = data_path.parent
        df_source = pd.read_csv(data_path, na_values="?", skipinitialspace=True)
        df = df_source.drop(columns=["Id"], errors="ignore").copy()

        # MSSubClass — числовой код категории, а не количественная величина.
        if "MSSubClass" in df.columns:
            df["MSSubClass"] = df["MSSubClass"].astype("Int64").astype("string")

        required_columns = {"SalePrice", "LotFrontage", "Alley", "LotArea", "GrLivArea"}
        missing_required = required_columns.difference(df.columns)
        if missing_required:
            raise ValueError(
                "В CSV отсутствуют ожидаемые столбцы: "
                + ", ".join(sorted(missing_required))
            )

        overview_html = (
            f"<p><b>Исходный CSV:</b> {html.escape(str(data_path))}</p>"
            f"<p><b>Размер исходного файла:</b> {df_source.shape}</p>"
            f"<p><b>Размер после исключения Id:</b> {df.shape}</p>"
            f"<p><b>Целевая переменная:</b> <code>SalePrice</code>.</p>"
            + table_html(df.head(), "Первые пять строк")
        )
        add_section("Лабораторная работа № 1. Анализ пропущенных значений и выбросов", overview_html)

        # ---------- 2.1. Первичный анализ ----------
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        cat_cols = df.select_dtypes(
            include=["object", "string", "category", "bool"]
        ).columns.tolist()

        numeric_stats = df[num_cols].agg(
            ["min", "max", "mean", "median", "std", "count"]
        ).T
        numeric_stats["Q1"] = df[num_cols].quantile(0.25)
        numeric_stats["Q3"] = df[num_cols].quantile(0.75)
        numeric_stats = numeric_stats[
            ["count", "min", "max", "mean", "median", "std", "Q1", "Q3"]
        ].round(2)

        categorical_rows = []
        for category_column in cat_cols:
            categorical_rows.append(
                {
                    "Признак": category_column,
                    "Уникальных значений": int(df[category_column].nunique(dropna=True)),
                    "Наиболее частые категории (количество)": format_top_categories(
                        df[category_column], limit=5
                    ),
                }
            )
        categorical_stats = pd.DataFrame(categorical_rows)

        suspicious_checks = {
            "SalePrice <= 0": int((df["SalePrice"] <= 0).sum()),
            "LotArea <= 0": int((df["LotArea"] <= 0).sum()),
            "GrLivArea <= 0": int((df["GrLivArea"] <= 0).sum()),
            "YearBuilt > YrSold": int((df["YearBuilt"] > df["YrSold"]).sum()),
        }
        suspicious_table = pd.DataFrame(
            {"Количество случаев": pd.Series(suspicious_checks)}
        )

        type_summary = pd.DataFrame(
            {
                "Тип признаков": ["Числовые", "Категориальные"],
                "Количество": [len(num_cols), len(cat_cols)],
            }
        )
        add_section(
            "2.1. Первичный анализ набора данных",
            table_html(type_summary, "Типы признаков")
            + table_html(numeric_stats, "Описательные статистики числовых признаков")
            + table_html(categorical_stats, "Частоты категориальных признаков", max_rows=100)
            + table_html(suspicious_table, "Проверка подозрительных значений"),
        )

        # ---------- 2.2. Анализ пропусков ----------
        missing_count = df.isna().sum().sort_values(ascending=False)
        missing_pct = (missing_count / len(df) * 100).round(2)
        missing_table = pd.DataFrame(
            {"Пропусков": missing_count, "Доля, %": missing_pct}
        )
        missing_table = missing_table[missing_table["Пропусков"] > 0]

        row_missing = df.isna().sum(axis=1)
        row_missing_table = (
            row_missing.value_counts()
            .sort_index()
            .rename_axis("Пропусков в строке")
            .to_frame("Количество строк")
        )

        missing_fig, missing_ax = plt.subplots(figsize=(11, 7))
        if not missing_table.empty:
            missing_table["Доля, %"].sort_values().plot(
                kind="barh", ax=missing_ax, color="steelblue"
            )
        missing_ax.set_title("Доля пропущенных значений по признакам")
        missing_ax.set_xlabel("Пропуски, %")
        missing_ax.set_ylabel("Признак")
        missing_fig.tight_layout()

        missingness_rows = []
        for missing_column in ["LotFrontage", "Alley", "GarageYrBlt"]:
            if missing_column in df.columns:
                grouped = df.assign(
                    _is_missing=df[missing_column].isna()
                ).groupby("_is_missing")["SalePrice"].agg(
                    ["count", "mean", "median"]
                )
                for missing_flag, stats_row in grouped.iterrows():
                    missingness_rows.append(
                        {
                            "Признак": missing_column,
                            "Группа": "Пропуск" if missing_flag else "Значение указано",
                            "Количество": int(stats_row["count"]),
                            "Средняя цена": stats_row["mean"],
                            "Медианная цена": stats_row["median"],
                        }
                    )
        missingness_table = pd.DataFrame(missingness_rows)

        add_section(
            "2.2. Анализ пропущенных значений",
            table_html(missing_table, "Пропуски по признакам")
            + figure_html(missing_fig, "Распределение пропусков по признакам")
            + table_html(row_missing_table, "Количество пропусков в одной записи")
            + table_html(
                missingness_table.round(2),
                "Сравнение SalePrice для записей с пропуском и без него",
            )
            + "<p>Часть пропусков в Ames Housing может обозначать отсутствие элемента дома, "
            "например отсутствие подъездного переулка, гаража, подвала или бассейна. "
            "По одной таблице нельзя достоверно доказать механизм MCAR/MAR/MNAR. "
            "Сравнение групп по цене даёт только косвенные признаки.</p>",
        )

        # ---------- 2.3. Выбор способов обработки пропусков ----------
        imputation_plan = pd.DataFrame(
            [
                ["LotFrontage", "Числовой", "Медиана по Neighborhood; резерв — общая медиана", "Учитывает особенности районов и устойчива к экстремальным значениям."],
                ["MasVnrArea", "Числовой", "0 при отсутствии облицовки; иначе медиана", "Нулевая площадь соответствует отсутствию облицовки."],
                ["GarageYrBlt", "Числовой", "0 для домов без гаража; остальные — медианой", "Отсутствие гаража не следует заменять условным годом."],
                ["Alley", "Категориальный", "No alley access", "Пропуск интерпретируется как отсутствие переулка."],
                ["Признаки подвала", "Категориальные", "No basement", "Отсутствие подвала является характеристикой дома."],
                ["Признаки гаража", "Категориальные", "No garage", "Отсутствие гаража является характеристикой дома."],
                ["FireplaceQu, PoolQC, Fence, MiscFeature", "Категориальные", "Отдельные категории отсутствия", "Сохраняется смысл отсутствующего объекта."],
                ["Остальные категориальные признаки", "Категориальные", "Unknown", "Сохраняется факт отсутствия записи."],
            ],
            columns=["Признак", "Тип", "Метод", "Обоснование"],
        )
        add_section(
            "2.3. Выбор способов обработки пропущенных значений",
            table_html(imputation_plan)
            + "<p>Заполнение средним или медианой может уменьшить дисперсию и создать "
            "искусственное скопление значений. Категория Unknown сохраняет факт "
            "отсутствия записи, а семантические категории No garage / No basement "
            "сохраняют смысл исходного описания.</p>",
        )

        # ---------- 2.4. Сравнение способов заполнения ----------
        frontage_original = df["LotFrontage"].copy()
        frontage_mean = frontage_original.fillna(frontage_original.mean())
        frontage_median = frontage_original.fillna(frontage_original.median())
        frontage_group_median = df.groupby("Neighborhood")["LotFrontage"].transform(
            lambda group: group.fillna(group.median())
        )
        frontage_group_median = frontage_group_median.fillna(
            frontage_original.median()
        )

        numeric_strategies = {
            "Среднее": frontage_mean,
            "Медиана": frontage_median,
            "Медиана по районам": frontage_group_median,
        }
        numeric_fill_rows = []
        for strategy_label, strategy_series in numeric_strategies.items():
            numeric_fill_rows.append(
                {
                    "Стратегия": strategy_label,
                    "Среднее": strategy_series.mean(),
                    "Медиана": strategy_series.median(),
                    "Стандартное отклонение": strategy_series.std(),
                    "Q1": strategy_series.quantile(0.25),
                    "Q3": strategy_series.quantile(0.75),
                }
            )
        numeric_fill_rows.append(
            {
                "Стратегия": "Исходные значения",
                "Среднее": frontage_original.mean(),
                "Медиана": frontage_original.median(),
                "Стандартное отклонение": frontage_original.std(),
                "Q1": frontage_original.quantile(0.25),
                "Q3": frontage_original.quantile(0.75),
            }
        )
        numeric_fill_comparison = pd.DataFrame(numeric_fill_rows).set_index("Стратегия")

        frontage_fig, frontage_axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
        frontage_axes[0].hist(frontage_original.dropna(), bins=25, edgecolor="black")
        frontage_axes[0].set_title("Исходные данные")
        for axis, (strategy_label, strategy_series) in zip(
            frontage_axes[1:], numeric_strategies.items()
        ):
            axis.hist(strategy_series, bins=25, edgecolor="black")
            axis.set_title(strategy_label)
        for axis in frontage_axes:
            axis.set_xlabel("LotFrontage, футы")
        frontage_axes[0].set_ylabel("Количество домов")
        frontage_fig.suptitle("Сравнение стратегий заполнения LotFrontage", y=1.03)
        frontage_fig.tight_layout()

        alley_original = df["Alley"].copy()
        alley_mode_value = alley_original.mode(dropna=True).iloc[0]
        alley_mode = alley_original.fillna(alley_mode_value)
        alley_no_access = alley_original.fillna("No alley access")
        alley_frequency = pd.concat(
            {
                "Исходное": alley_original.value_counts(dropna=False),
                "Заполнение модой": alley_mode.value_counts(dropna=False),
                "Категория No alley access": alley_no_access.value_counts(dropna=False),
            },
            axis=1,
        ).fillna(0).astype(int)

        add_section(
            "2.4. Сравнение способов заполнения пропусков",
            table_html(numeric_fill_comparison.round(2), "Числовой признак LotFrontage")
            + figure_html(frontage_fig, "Гистограммы стратегий заполнения LotFrontage")
            + table_html(alley_frequency, "Категориальный признак Alley")
            + f"<p>Для Alley мода исходных непустых значений — "
            f"<b>{html.escape(str(alley_mode_value))}</b>. Вариант No alley access "
            "семантически предпочтительнее, если пустое значение обозначает отсутствие "
            "переулка. Заполнение модой искусственно увеличивает частоту существующего "
            "типа переулка.</p>",
        )

        # ---------- 2.5. Исследование распределений ----------
        distribution_features = ["LotArea", "GrLivArea"]
        distribution_fig, distribution_axes = plt.subplots(
            2, 3, figsize=(15, 8)
        )
        normality_rows = []
        for feature_index, feature_name in enumerate(distribution_features):
            values = df[feature_name].dropna().astype(float)
            log_values = np.log1p(values)
            distribution_axes[feature_index, 0].hist(
                values, bins=35, edgecolor="black"
            )
            distribution_axes[feature_index, 0].set_title(
                f"{feature_name}: исходное распределение"
            )
            stats.probplot(
                values, dist="norm", plot=distribution_axes[feature_index, 1]
            )
            distribution_axes[feature_index, 1].set_title(
                f"{feature_name}: Q–Q, исходные значения"
            )
            stats.probplot(
                log_values, dist="norm", plot=distribution_axes[feature_index, 2]
            )
            distribution_axes[feature_index, 2].set_title(
                f"{feature_name}: Q–Q, log(1 + x)"
            )
            raw_p = stats.normaltest(values).pvalue
            log_p = stats.normaltest(log_values).pvalue
            normality_rows.append(
                {
                    "Признак": feature_name,
                    "p-value исходных значений": raw_p,
                    "Вывод для исходных": "отклоняем нормальность" if raw_p < 0.05 else "нет оснований отклонить нормальность",
                    "p-value log(1+x)": log_p,
                    "Вывод после log1p": "отклоняем нормальность" if log_p < 0.05 else "нет оснований отклонить нормальность",
                    "Асимметрия исходных": values.skew(),
                    "Асимметрия log1p": log_values.skew(),
                }
            )
        distribution_fig.tight_layout()
        normality_table = pd.DataFrame(normality_rows).set_index("Признак")

        add_section(
            "2.5. Исследование распределений числовых признаков",
            figure_html(
                distribution_fig,
                "Гистограммы и Q-Q диаграммы LotArea и GrLivArea",
            )
            + table_html(normality_table.round(4), "Тест Д’Агостино и коэффициент асимметрии")
            + "<p>Гипотеза состоит в том, что площади участков и жилого пространства "
            "имеют правостороннюю асимметрию: небольших и средних объектов больше, "
            "чем очень больших. Логарифмическое преобразование log(1+x) проверяется "
            "как способ уменьшить асимметрию. p-value рассматривается вместе с Q–Q "
            "графиками и коэффициентом асимметрии.</p>",
        )

        # ---------- 2.6. Обнаружение выбросов ----------
        def detect_three_sigma(series):
            mean_value = series.mean()
            std_value = series.std()
            lower_bound = mean_value - 3 * std_value
            upper_bound = mean_value + 3 * std_value
            mask = (series < lower_bound) | (series > upper_bound)
            return lower_bound, upper_bound, series[mask]

        def detect_iqr(series, coefficient=1.5):
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            interquartile_range = q3 - q1
            lower_bound = q1 - coefficient * interquartile_range
            upper_bound = q3 + coefficient * interquartile_range
            mask = (series < lower_bound) | (series > upper_bound)
            return lower_bound, upper_bound, series[mask]

        def detect_quantile(series, lower_quantile=0.05, upper_quantile=0.95):
            lower_bound = series.quantile(lower_quantile)
            upper_bound = series.quantile(upper_quantile)
            mask = (series < lower_bound) | (series > upper_bound)
            return lower_bound, upper_bound, series[mask]

        detector_methods = {
            "3 сигмы": detect_three_sigma,
            "IQR (K=1.5)": detect_iqr,
            "Квантили 5%-95%": detect_quantile,
        }
        outlier_rows = []
        outlier_sets = {}
        for feature_name in distribution_features:
            values = df[feature_name].dropna()
            outlier_sets[feature_name] = {}
            for method_name, detector in detector_methods.items():
                lower_bound, upper_bound, outliers = detector(values)
                outlier_sets[feature_name][method_name] = set(outliers.index)
                outlier_rows.append(
                    {
                        "Признак": feature_name,
                        "Метод": method_name,
                        "Нижняя граница": lower_bound,
                        "Верхняя граница": upper_bound,
                        "Количество": len(outliers),
                        "Доля, %": len(outliers) / len(values) * 100,
                    }
                )
        outlier_comparison = pd.DataFrame(outlier_rows)

        overlap_rows = []
        for feature_name, method_sets in outlier_sets.items():
            method_names = list(method_sets)
            for first_index in range(len(method_names)):
                for second_index in range(first_index + 1, len(method_names)):
                    first_method = method_names[first_index]
                    second_method = method_names[second_index]
                    first_set = method_sets[first_method]
                    second_set = method_sets[second_method]
                    overlap_rows.append(
                        {
                            "Признак": feature_name,
                            "Методы": f"{first_method} / {second_method}",
                            "Общих наблюдений": len(first_set & second_set),
                            "Только первый метод": len(first_set - second_set),
                            "Только второй метод": len(second_set - first_set),
                        }
                    )
        overlap_table = pd.DataFrame(overlap_rows)

        box_fig, box_axes = plt.subplots(1, 2, figsize=(12, 4))
        for axis, feature_name in zip(box_axes, distribution_features):
            sns.boxplot(y=df[feature_name], ax=axis)
            axis.set_title(feature_name)
        box_fig.tight_layout()

        add_section(
            "2.6. Обнаружение выбросов и сравнение методов",
            table_html(outlier_comparison.round(2), "Сравнение методов обнаружения выбросов")
            + table_html(overlap_table, "Пересечение множеств найденных наблюдений")
            + figure_html(box_fig, "Диаграммы размаха LotArea и GrLivArea")
            + "<p>Используются правило трёх сигм, межквартильный размах и квантильный "
            "метод. Квантильный подход выделяет приблизительно заданную долю наблюдений, "
            "поэтому сам по себе не доказывает ошибочность значений. Большая площадь "
            "участка или дома может быть реальной характеристикой недвижимости.</p>",
        )

        # ---------- 2.7. Обработка экстремальных значений ----------
        df_outlier_processed = df.copy()
        winsor_rows = []
        for feature_name in distribution_features:
            lower_bound, upper_bound = df_outlier_processed[feature_name].quantile(
                [0.01, 0.99]
            )
            before_values = df_outlier_processed[feature_name].copy()
            df_outlier_processed[feature_name] = before_values.clip(
                lower_bound, upper_bound
            )
            after_values = df_outlier_processed[feature_name]
            winsor_rows.append(
                {
                    "Признак": feature_name,
                    "Нижняя граница 1%": lower_bound,
                    "Верхняя граница 99%": upper_bound,
                    "Значений ниже границы": int((before_values < lower_bound).sum()),
                    "Значений выше границы": int((before_values > upper_bound).sum()),
                    "Минимум до": before_values.min(),
                    "Максимум до": before_values.max(),
                    "Минимум после": after_values.min(),
                    "Максимум после": after_values.max(),
                }
            )
        winsor_summary = pd.DataFrame(winsor_rows).set_index("Признак")

        winsor_fig, winsor_axes = plt.subplots(2, 2, figsize=(12, 8))
        for feature_index, feature_name in enumerate(distribution_features):
            winsor_axes[feature_index, 0].hist(
                df[feature_name], bins=35, edgecolor="black"
            )
            winsor_axes[feature_index, 0].set_title(
                f"{feature_name}: до обработки"
            )
            winsor_axes[feature_index, 1].hist(
                df_outlier_processed[feature_name], bins=35, edgecolor="black"
            )
            winsor_axes[feature_index, 1].set_title(
                f"{feature_name}: после винзоризации"
            )
        winsor_fig.tight_layout()

        comparison_outliers = pd.DataFrame(
            {
                "До обработки": df[["LotArea", "GrLivArea", "SalePrice"]]
                .describe()
                .loc[["mean", "50%", "std", "min", "max"]]
                .stack(),
                "После обработки": df_outlier_processed[
                    ["LotArea", "GrLivArea", "SalePrice"]
                ]
                .describe()
                .loc[["mean", "50%", "std", "min", "max"]]
                .stack(),
            }
        )
        comparison_outliers.index.names = ["Признак", "Статистика"]

        add_section(
            "2.7. Обработка выбросов",
            table_html(winsor_summary.round(2), "Параметры винзоризации")
            + figure_html(winsor_fig, "Сравнение распределений до и после винзоризации")
            + table_html(comparison_outliers.round(2), "Изменение характеристик выбранных признаков")
            + "<p>Для LotArea и GrLivArea применяется винзоризация по 1-му и 99-му "
            "процентилям. Строки не удаляются. SalePrice не винзоризируется: очень "
            "дорогие дома могут быть реальными объектами, поэтому изменять целевую "
            "переменную только по статистическому критерию нецелесообразно.</p>",
        )

        # ---------- 2.8. Итоговая обработка пропусков ----------
        df_final_clean = df_outlier_processed.copy()
        missing_before = int(df.isna().sum().sum())

        if "LotFrontage" in df_final_clean.columns:
            grouped_frontage = df_final_clean.groupby("Neighborhood")[
                "LotFrontage"
            ].transform(lambda group: group.fillna(group.median()))
            df_final_clean["LotFrontage"] = grouped_frontage.fillna(
                df_final_clean["LotFrontage"].median()
            )

        if {"MasVnrArea", "MasVnrType"}.issubset(df_final_clean.columns):
            no_veneer = df_final_clean["MasVnrType"].eq("None")
            missing_area = df_final_clean["MasVnrArea"].isna()
            df_final_clean.loc[missing_area & no_veneer, "MasVnrArea"] = 0
            remaining_area = df_final_clean["MasVnrArea"].isna()
            area_median = df_final_clean["MasVnrArea"].median()
            df_final_clean.loc[remaining_area, "MasVnrArea"] = area_median

        if {"GarageYrBlt", "GarageType"}.issubset(df_final_clean.columns):
            no_garage = df_final_clean["GarageType"].isna()
            df_final_clean.loc[
                no_garage & df_final_clean["GarageYrBlt"].isna(), "GarageYrBlt"
            ] = 0
            garage_year_median = df_final_clean["GarageYrBlt"].replace(0, np.nan).median()
            df_final_clean["GarageYrBlt"] = df_final_clean["GarageYrBlt"].fillna(
                garage_year_median
            )

        structural_missing = {
            "Alley": "No alley access",
            "BsmtQual": "No basement",
            "BsmtCond": "No basement",
            "BsmtExposure": "No basement",
            "BsmtFinType1": "No basement",
            "BsmtFinType2": "No basement",
            "FireplaceQu": "No fireplace",
            "GarageType": "No garage",
            "GarageFinish": "No garage",
            "GarageQual": "No garage",
            "GarageCond": "No garage",
            "PoolQC": "No pool",
            "Fence": "No fence",
            "MiscFeature": "No feature",
        }
        for structural_column, replacement_value in structural_missing.items():
            if structural_column in df_final_clean.columns:
                df_final_clean[structural_column] = df_final_clean[
                    structural_column
                ].fillna(replacement_value)

        if {"MasVnrType", "MasVnrArea"}.issubset(df_final_clean.columns):
            missing_veneer_type = (
                df_final_clean["MasVnrType"].isna()
                & df_final_clean["MasVnrArea"].eq(0)
            )
            df_final_clean.loc[missing_veneer_type, "MasVnrType"] = "None"

        numeric_columns_with_missing = df_final_clean.select_dtypes(
            include=np.number
        ).columns[df_final_clean.select_dtypes(include=np.number).isna().any()].tolist()
        for numeric_column in numeric_columns_with_missing:
            median_value = df_final_clean[numeric_column].median()
            if pd.notna(median_value):
                df_final_clean[numeric_column] = df_final_clean[numeric_column].fillna(
                    median_value
                )

        categorical_columns_with_missing = df_final_clean.select_dtypes(
            include=["object", "string", "category", "bool"]
        ).columns[df_final_clean.select_dtypes(
            include=["object", "string", "category", "bool"]
        ).isna().any()].tolist()
        for categorical_column in categorical_columns_with_missing:
            df_final_clean[categorical_column] = df_final_clean[
                categorical_column
            ].fillna("Unknown")

        missing_after = int(df_final_clean.isna().sum().sum())
        output_path = data_dir / "ames_housing_clean.csv"
        df_final_clean.to_csv(output_path, index=False)

        final_summary = pd.DataFrame(
            {
                "Исходный набор": [
                    len(df),
                    df.shape[1],
                    missing_before,
                    df["LotArea"].max(),
                    df["GrLivArea"].max(),
                    df["SalePrice"].mean(),
                    df["SalePrice"].std(),
                ],
                "Обработанный набор": [
                    len(df_final_clean),
                    df_final_clean.shape[1],
                    missing_after,
                    df_final_clean["LotArea"].max(),
                    df_final_clean["GrLivArea"].max(),
                    df_final_clean["SalePrice"].mean(),
                    df_final_clean["SalePrice"].std(),
                ],
            },
            index=[
                "Количество строк",
                "Количество признаков",
                "Общее число пропусков",
                "Максимум LotArea",
                "Максимум GrLivArea",
                "Среднее SalePrice",
                "Стандартное отклонение SalePrice",
            ],
        )

        final_body = (
            table_html(final_summary.round(2), "Сводное сравнение наборов данных")
            + f"<p><b>Пропусков до обработки:</b> {missing_before}</p>"
            + f"<p><b>Пропусков после обработки:</b> {missing_after}</p>"
            + f"<p><b>Итоговый CSV:</b> {html.escape(str(output_path))}</p>"
            + table_html(df_final_clean.head(), "Первые пять строк итогового набора")
        )
        if missing_after:
            remaining_missing = df_final_clean.isna().sum()
            remaining_missing = remaining_missing[remaining_missing > 0].to_frame(
                "Оставшиеся пропуски"
            )
            final_body += table_html(remaining_missing, "Признаки с оставшимися пропусками")
        final_body += (
            "<p>В итоговом наборе сохранены все строки. Числовые пропуски заполнены "
            "медианами с учётом района или смысла признака; пропуски, означающие "
            "отсутствие элементов дома, заменены отдельными категориями. Остальные "
            "категориальные пропуски получили значение Unknown.</p>"
            "<p>Влияние крайних значений ограничено винзоризацией LotArea и GrLivArea "
            "по 1-му и 99-му процентилям. Целевая переменная SalePrice не изменялась. "
            "Статистически экстремальные наблюдения не обязательно являются ошибками.</p>"
        )
        add_section("2.8. Сравнение исходного и обработанного наборов данных", final_body)

        # ---------- Формирование единого HTML-отчёта ----------
        style = """
        <style>
          .ames-report {font-family: Arial, sans-serif; color: #202124; line-height: 1.5;}
          .ames-report h1 {font-size: 1.7rem; margin: 0 0 1rem;}
          .ames-report h2 {font-size: 1.35rem; margin: 1.8rem 0 .7rem; padding-bottom: .35rem; border-bottom: 1px solid #ddd;}
          .ames-report h3 {font-size: 1.05rem; margin: 1rem 0 .5rem;}
          .ames-report section {margin-bottom: 1.5rem;}
          .ames-report p {margin: .45rem 0;}
          .ames-report .data-table {border-collapse: collapse; width: 100%; font-size: .88rem; margin: .5rem 0 1rem; display: block; overflow-x: auto;}
          .ames-report .data-table th, .ames-report .data-table td {border: 1px solid #ddd; padding: 6px 9px; text-align: left; vertical-align: top;}
          .ames-report .data-table th {background: #f2f4f7; font-weight: 600;}
          .ames-report .chart {margin: .8rem 0 1.2rem;}
          .ames-report .chart img {max-width: 100%; height: auto;}
          .ames-report code {background: #f3f4f6; padding: 1px 4px; border-radius: 3px;}
        </style>
        """
        report_content = "".join(sections)
        return (
            '<div class="ames-report">'
            + style
            + "<h1>Лабораторная работа № 1. Анализ пропусков и выбросов</h1>"
            + report_content
            + "</div>"
        )

    mo.Html(build_report())
    return


if __name__ == "__main__":
    app.run()
