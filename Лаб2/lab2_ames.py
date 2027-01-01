import marimo

__generated_with = "0.25.0"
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
        import seaborn as sns
        from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

        sns.set_theme(style="whitegrid")
        pd.set_option("display.max_columns", 100)
        pd.set_option("display.width", 160)

        # ------------------------------------------------------------------
        # Вспомогательные функции для формирования отчёта
        # ------------------------------------------------------------------
        sections = []

        def add_section(title, body=""):
            sections.append(
                f'<section><h2>{html.escape(str(title))}</h2>{body}</section>'
            )

        def table_html(table, title=None, max_rows=100):
            if not isinstance(table, pd.DataFrame):
                table = pd.DataFrame(table)
            title_html = (
                f"<h3>{html.escape(str(title))}</h3>" if title else ""
            )
            return title_html + table.to_html(
                border=0,
                classes="data-table",
                escape=True,
                max_rows=max_rows,
                na_rep="—",
                float_format=lambda value: f"{value:,.3f}",
            )

        def figure_html(figure, alt_text):
            image_buffer = io.BytesIO()
            figure.savefig(
                image_buffer,
                format="png",
                dpi=135,
                bbox_inches="tight",
                facecolor="white",
            )
            plt.close(figure)
            encoded_image = base64.b64encode(
                image_buffer.getvalue()
            ).decode("ascii")
            return (
                '<figure class="chart"><img '
                f'src="data:image/png;base64,{encoded_image}" '
                f'alt="{html.escape(str(alt_text))}"></figure>'
            )

        def safe_corr(first_series, second_series, method="pearson"):
            pair = pd.concat(
                [first_series, second_series], axis=1
            ).replace([np.inf, -np.inf], np.nan).dropna()
            if len(pair) < 3 or pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
                return np.nan
            return pair.iloc[:, 0].corr(pair.iloc[:, 1], method=method)

        def text_value(value):
            return "Unknown" if pd.isna(value) else str(value)

        # ------------------------------------------------------------------
        # Поиск и загрузка данных.
        # В приоритете результат ЛР №1: ames_housing_clean.csv.
        # Если его нет, используется исходный house_prices.csv.
        # ------------------------------------------------------------------
        source_url = (
            "https://raw.githubusercontent.com/INRIA/scikit-learn-mooc/"
            "main/datasets/house_prices.csv"
        )
        try:
            script_directory = Path(__file__).resolve().parent
        except NameError:
            script_directory = Path.cwd()

        possible_data_directories = [
            script_directory / "data",
            script_directory,
            Path.cwd() / "data",
            Path.cwd(),
            Path.home() / "Downloads" / "lab1_ames_package" / "data",
        ]

        clean_candidates = [
            directory / "ames_housing_clean.csv"
            for directory in possible_data_directories
        ]
        raw_candidates = [
            directory / "house_prices.csv"
            for directory in possible_data_directories
        ]

        clean_path = next(
            (candidate for candidate in clean_candidates if candidate.exists()),
            None,
        )
        raw_path = next(
            (candidate for candidate in raw_candidates if candidate.exists()),
            None,
        )

        if clean_path is not None:
            data_path = clean_path
            data_source_description = (
                "Использован очищенный набор ames_housing_clean.csv, "
                "полученный в лабораторной работе №1."
            )
            data_kind = "clean"
        else:
            if raw_path is None:
                download_directory = script_directory / "data"
                download_directory.mkdir(parents=True, exist_ok=True)
                raw_path = download_directory / "house_prices.csv"
                download_request = urllib.request.Request(
                    source_url,
                    headers={"User-Agent": "Mozilla/5.0 (AmesHousingLab2/1.0)"},
                )
                try:
                    with urllib.request.urlopen(download_request, timeout=60) as response:
                        raw_path.write_bytes(response.read())
                except Exception as download_error:
                    raise RuntimeError(
                        "Не удалось найти ames_housing_clean.csv или house_prices.csv. "
                        "Положите файл из первой лабораторной в папку data рядом "
                        "с lab2_ames.py. Ожидаемое имя очищенного файла: "
                        "ames_housing_clean.csv. Исходный файл: house_prices.csv. "
                        f"Источник для ручной загрузки: {source_url}. "
                        f"Причина ошибки загрузки: {download_error}"
                    ) from download_error
            data_path = raw_path
            data_source_description = (
                "Очищенный файл первой лабораторной не найден. Использован "
                "исходный house_prices.csv; пропуски обработаны внутри программы."
            )
            data_kind = "raw"

        df = pd.read_csv(data_path, na_values=["?"], skipinitialspace=True)
        original_shape = df.shape
        df = df.drop(columns=["Id"], errors="ignore").copy()

        if "SalePrice" not in df.columns:
            raise ValueError(
                "В выбранном CSV не найден столбец SalePrice. "
                "Проверьте, что загружен набор Ames Housing из первой лабораторной."
            )

        # MSSubClass — числовой код класса здания, а не количественная величина.
        if "MSSubClass" in df.columns:
            def subclass_to_category(value):
                if pd.isna(value):
                    return np.nan
                try:
                    numeric_value = float(value)
                    if numeric_value.is_integer():
                        return str(int(numeric_value))
                except (TypeError, ValueError):
                    pass
                return str(value)

            df["MSSubClass"] = df["MSSubClass"].map(
                subclass_to_category
            ).astype("string")

        # Если в качестве источника попался исходный CSV, восстанавливаем
        # отсутствие структурных элементов дома и заполняем оставшиеся пропуски.
        # На основной сценарий (очищенный CSV из ЛР №1) это не влияет.
        structural_missing_values = {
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
            "MasVnrType": "None",
        }
        for structural_column, replacement_value in structural_missing_values.items():
            if structural_column in df.columns:
                df[structural_column] = df[structural_column].fillna(
                    replacement_value
                )

        if "LotFrontage" in df.columns and "Neighborhood" in df.columns:
            lot_frontage_by_neighborhood = df.groupby(
                "Neighborhood", dropna=False
            )["LotFrontage"].transform(
                lambda neighborhood_values: neighborhood_values.fillna(
                    neighborhood_values.median()
                )
            )
            df["LotFrontage"] = lot_frontage_by_neighborhood.fillna(
                df["LotFrontage"].median()
            )

        if {"MasVnrArea", "MasVnrType"}.issubset(df.columns):
            missing_veneer_area = df["MasVnrArea"].isna()
            has_no_veneer = df["MasVnrType"].astype("string").eq("None")
            df.loc[missing_veneer_area & has_no_veneer, "MasVnrArea"] = 0
            df["MasVnrArea"] = df["MasVnrArea"].fillna(
                df["MasVnrArea"].median()
            )

        if {"GarageYrBlt", "GarageType"}.issubset(df.columns):
            no_garage_mask = df["GarageType"].astype("string").eq("No garage")
            df.loc[no_garage_mask & df["GarageYrBlt"].isna(), "GarageYrBlt"] = 0
            garage_years_for_median = df["GarageYrBlt"].replace(0, np.nan)
            df["GarageYrBlt"] = df["GarageYrBlt"].fillna(
                garage_years_for_median.median()
            )

        # Удаляем строки только с отсутствующей целевой переменной.
        df["SalePrice"] = pd.to_numeric(df["SalePrice"], errors="coerce")
        rows_before_target_check = len(df)
        df = df.dropna(subset=["SalePrice"]).copy()
        rows_without_target = rows_before_target_check - len(df)

        # Остаточные пропуски: числовые — медианой, категориальные — Unknown.
        numeric_columns_for_fill = df.select_dtypes(include=np.number).columns.tolist()
        for numeric_column in numeric_columns_for_fill:
            if df[numeric_column].isna().any():
                df[numeric_column] = df[numeric_column].fillna(
                    df[numeric_column].median()
                )

        categorical_columns_for_fill = df.select_dtypes(
            include=["object", "string", "category", "bool"]
        ).columns.tolist()
        for categorical_column in categorical_columns_for_fill:
            if df[categorical_column].isna().any():
                df[categorical_column] = df[categorical_column].fillna("Unknown")

        if df.isna().any().any():
            raise ValueError(
                "После подготовки данных остались пропуски. "
                "Проверьте содержимое исходного CSV."
            )

        data_directory = data_path.parent
        input_info_html = (
            f"<p><b>Входной CSV:</b> {html.escape(str(data_path))}</p>"
            f"<p><b>Размер файла до исключения Id:</b> {original_shape}</p>"
            f"<p><b>Размер используемой таблицы:</b> {df.shape}</p>"
            f"<p>{html.escape(data_source_description)}</p>"
            f"<p><b>Строк без целевого значения, исключено:</b> {rows_without_target}</p>"
            + table_html(df.head(), "Первые пять строк")
        )

        # ------------------------------------------------------------------
        # 2.1. Первичный анализ признакового пространства
        # ------------------------------------------------------------------
        categorical_features = df.select_dtypes(
            include=["object", "string", "category", "bool"]
        ).columns.tolist()
        numeric_features = df.select_dtypes(include=np.number).columns.tolist()
        predictor_numeric_features = [
            feature for feature in numeric_features if feature != "SalePrice"
        ]

        numeric_description = df[numeric_features].describe().T
        numeric_description = numeric_description[
            ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
        ].round(2)

        categorical_summary_rows = []
        for categorical_feature in categorical_features:
            category_counts = df[categorical_feature].value_counts(dropna=False)
            most_common_items = []
            for category_value, category_count in category_counts.head(5).items():
                most_common_items.append(
                    f"{text_value(category_value)} — {int(category_count)}"
                )
            categorical_summary_rows.append(
                {
                    "Признак": categorical_feature,
                    "Уникальных категорий": int(df[categorical_feature].nunique()),
                    "Частые значения": "; ".join(most_common_items),
                }
            )
        categorical_summary = pd.DataFrame(categorical_summary_rows)

        feature_type_summary = pd.DataFrame(
            {
                "Группа": [
                    "Числовые признаки, включая SalePrice",
                    "Категориальные признаки",
                    "Всего столбцов после удаления Id",
                ],
                "Количество": [
                    len(numeric_features),
                    len(categorical_features),
                    df.shape[1],
                ],
            }
        )

        target_description = df["SalePrice"].describe().to_frame("SalePrice").round(2)
        add_section(
            "2.1. Первичный анализ признакового пространства",
            input_info_html
            + table_html(feature_type_summary, "Типы признаков")
            + table_html(numeric_description, "Описательные статистики числовых признаков", max_rows=120)
            + table_html(categorical_summary, "Частотные характеристики категориальных признаков", max_rows=120)
            + table_html(target_description, "Целевая переменная SalePrice")
            + "<p><b>Целевая переменная:</b> SalePrice — фактическая цена продажи дома. "
            "Это непрерывный числовой признак.</p>"
            + "<p><b>Примеры признаков:</b> GrLivArea — жилая площадь над землёй; "
            "LotArea — площадь участка; OverallQual — общая оценка качества; "
            "YearBuilt — год постройки; Neighborhood — район; GarageCars — вместимость гаража.</p>",
        )

        # ------------------------------------------------------------------
        # 2.2. Кодирование категориальных признаков
        # ------------------------------------------------------------------
        ordinal_mappings = {
            "ExterQual": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
            "ExterCond": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
            "BsmtQual": {
                "No basement": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5
            },
            "BsmtCond": {
                "No basement": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5
            },
            "HeatingQC": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
            "KitchenQual": {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5},
            "FireplaceQu": {
                "No fireplace": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5
            },
            "GarageQual": {
                "No garage": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5
            },
            "GarageCond": {
                "No garage": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5
            },
            "PoolQC": {
                "No pool": 0, "Fa": 1, "TA": 2, "Gd": 3, "Ex": 4
            },
            "BsmtExposure": {
                "No basement": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4
            },
            "BsmtFinType1": {
                "No basement": 0, "Unf": 1, "LwQ": 2, "Rec": 3,
                "BLQ": 4, "ALQ": 5, "GLQ": 6,
            },
            "BsmtFinType2": {
                "No basement": 0, "Unf": 1, "LwQ": 2, "Rec": 3,
                "BLQ": 4, "ALQ": 5, "GLQ": 6,
            },
            "GarageFinish": {
                "No garage": 0, "Unf": 1, "RFn": 2, "Fin": 3
            },
            "LandSlope": {"Gtl": 0, "Mod": 1, "Sev": 2},
            "LotShape": {"Reg": 0, "IR1": 1, "IR2": 2, "IR3": 3},
            "PavedDrive": {"N": 0, "P": 1, "Y": 2},
            "Utilities": {"ELO": 0, "NoSeWa": 1, "NoSewr": 2, "AllPub": 3},
        }

        encoded_parts = [df[numeric_features].copy()]
        encoding_report_rows = []
        encoding_notes = []

        for categorical_feature in categorical_features:
            categorical_values = df[categorical_feature].astype("string").fillna("Unknown")
            unique_values = sorted(categorical_values.unique().tolist())

            if categorical_feature in ordinal_mappings:
                selected_mapping = ordinal_mappings[categorical_feature]
                if all(value in selected_mapping for value in unique_values):
                    encoded_parts.append(
                        categorical_values.map(selected_mapping).astype("int64").rename(
                            categorical_feature
                        ).to_frame()
                    )
                    encoding_method = "Ordinal Encoding"
                    encoding_reason = "Категории имеют естественный порядок; коды отражают возрастание признака."
                else:
                    dummy_values = pd.get_dummies(
                        categorical_values,
                        prefix=categorical_feature,
                        prefix_sep="__",
                        dtype="int8",
                    )
                    encoded_parts.append(dummy_values)
                    encoding_method = "One-Hot Encoding"
                    encoding_reason = "Есть категории, не предусмотренные порядковой шкалой; безопаснее не задавать им искусственный порядок."
                    encoding_notes.append(
                        f"{categorical_feature}: использован One-Hot Encoding из-за неизвестных значений для заданной порядковой шкалы."
                    )
            elif len(unique_values) == 2:
                binary_mapping = {
                    category_value: code_value
                    for code_value, category_value in enumerate(unique_values)
                }
                encoded_parts.append(
                    categorical_values.map(binary_mapping).astype("int8").rename(
                        categorical_feature
                    ).to_frame()
                )
                encoding_method = "Бинарное кодирование 0/1"
                encoding_reason = "Две категории; отдельные два столбца One-Hot обычно избыточны."
            else:
                dummy_values = pd.get_dummies(
                    categorical_values,
                    prefix=categorical_feature,
                    prefix_sep="__",
                    dtype="int8",
                )
                encoded_parts.append(dummy_values)
                encoding_method = "One-Hot Encoding"
                encoding_reason = "Номинальные категории не имеют естественного порядка; каждая категория становится отдельным индикатором."

            encoding_report_rows.append(
                {
                    "Признак": categorical_feature,
                    "Тип": (
                        "Порядковый"
                        if categorical_feature in ordinal_mappings and encoding_method == "Ordinal Encoding"
                        else "Бинарный"
                        if len(unique_values) == 2 and categorical_feature not in ordinal_mappings
                        else "Номинальный / без надёжного порядка"
                    ),
                    "Категорий": len(unique_values),
                    "Метод кодирования": encoding_method,
                    "Обоснование": encoding_reason,
                }
            )

        encoded_df = pd.concat(encoded_parts, axis=1)
        if encoded_df.columns.duplicated().any():
            duplicated_column_names = encoded_df.columns[
                encoded_df.columns.duplicated()
            ].tolist()
            raise ValueError(
                "После кодирования возникли повторяющиеся названия столбцов: "
                + ", ".join(map(str, duplicated_column_names))
            )

        # OverallQual и OverallCond уже заданы целыми числами с естественным порядком.
        for already_ordinal_feature in ["OverallQual", "OverallCond"]:
            if already_ordinal_feature in df.columns:
                encoding_report_rows.append(
                    {
                        "Признак": already_ordinal_feature,
                        "Тип": "Порядковый числовой",
                        "Категорий": int(df[already_ordinal_feature].nunique()),
                        "Метод кодирования": "Оставлен в исходной числовой форме",
                        "Обоснование": "Значения уже представляют упорядоченную шкалу качества/состояния.",
                    }
                )

        encoding_report = pd.DataFrame(encoding_report_rows)
        add_section(
            "2.2. Кодирование категориальных признаков",
            table_html(encoding_report, "Выбранные способы кодирования", max_rows=120)
            + f"<p><b>Размер исходной таблицы:</b> {df.shape[1]} столбцов. "
            f"<b>Размер после кодирования:</b> {encoded_df.shape[1]} столбцов.</p>"
            + "<p>Для номинальных признаков применяется One-Hot Encoding: например, "
            "район или тип крыши не имеют числового порядка. Бинарные признаки "
            "переводятся в 0 и 1. Для признаков качества и состояния, где порядок "
            "категорий действительно существует, применяется Ordinal Encoding. "
            "OverallQual и OverallCond уже имеют порядковые числовые значения, поэтому "
            "их дополнительное кодирование не требуется.</p>"
            + "<p>One-Hot Encoding увеличивает число столбцов, но не заставляет анализ "
            "считать, например, район №4 лучше района №2.</p>"
            + ("<p><b>Примечания:</b> " + html.escape(" ".join(encoding_notes)) + "</p>" if encoding_notes else ""),
        )

        # ------------------------------------------------------------------
        # 2.3. Предметно обусловленное конструирование признаков
        # ------------------------------------------------------------------
        engineered_df = df.copy()

        def numeric_values(column_name):
            if column_name in engineered_df.columns:
                return pd.to_numeric(
                    engineered_df[column_name], errors="coerce"
                ).fillna(0)
            return pd.Series(0, index=engineered_df.index, dtype="float64")

        engineered_df["TotalSF"] = (
            numeric_values("TotalBsmtSF")
            + numeric_values("1stFlrSF")
            + numeric_values("2ndFlrSF")
        )
        engineered_df["TotalBath"] = (
            numeric_values("FullBath")
            + 0.5 * numeric_values("HalfBath")
            + numeric_values("BsmtFullBath")
            + 0.5 * numeric_values("BsmtHalfBath")
        )
        engineered_df["HouseAge"] = (
            numeric_values("YrSold") - numeric_values("YearBuilt")
        ).clip(lower=0)
        engineered_df["RemodAge"] = (
            numeric_values("YrSold") - numeric_values("YearRemodAdd")
        ).clip(lower=0)
        engineered_df["TotalPorchSF"] = (
            numeric_values("OpenPorchSF")
            + numeric_values("EnclosedPorch")
            + numeric_values("3SsnPorch")
            + numeric_values("ScreenPorch")
            + numeric_values("WoodDeckSF")
        )

        engineered_feature_names = [
            "TotalSF", "TotalBath", "HouseAge", "RemodAge", "TotalPorchSF"
        ]
        engineered_description = pd.DataFrame(
            [
                {
                    "Новый признак": "TotalSF",
                    "Формула": "TotalBsmtSF + 1stFlrSF + 2ndFlrSF",
                    "Смысл": "Суммарная площадь подвала и надземных этажей. Отражает общий размер дома.",
                },
                {
                    "Новый признак": "TotalBath",
                    "Формула": "FullBath + 0.5×HalfBath + BsmtFullBath + 0.5×BsmtHalfBath",
                    "Смысл": "Общее количество полноценных и половинных ванных комнат с учётом подвала.",
                },
                {
                    "Новый признак": "HouseAge",
                    "Формула": "YrSold − YearBuilt",
                    "Смысл": "Возраст дома на момент продажи.",
                },
                {
                    "Новый признак": "RemodAge",
                    "Формула": "YrSold − YearRemodAdd",
                    "Смысл": "Сколько лет прошло после последней реконструкции/модернизации.",
                },
                {
                    "Новый признак": "TotalPorchSF",
                    "Формула": "OpenPorchSF + EnclosedPorch + 3SsnPorch + ScreenPorch + WoodDeckSF",
                    "Смысл": "Суммарная площадь веранд, террас и настилов.",
                },
            ]
        )
        engineered_stats = engineered_df[engineered_feature_names].describe().T.round(2)

        for engineered_feature in engineered_feature_names:
            encoded_df[engineered_feature] = engineered_df[engineered_feature]

        add_section(
            "2.3. Предметно обусловленное конструирование признаков",
            table_html(engineered_description, "Сформированные признаки")
            + table_html(engineered_stats, "Статистики новых признаков")
            + "<p>Созданные признаки имеют понятную интерпретацию: суммарная площадь, "
            "количество ванных комнат, возраст дома и площадь наружных зон отдыха. "
            "Предполагается, что они могут быть связаны с ценой продажи, поскольку "
            "покупатели учитывают размер дома, удобство и состояние недвижимости. "
            "Эти предположения далее проверяются корреляционным анализом.</p>",
        )

        # ------------------------------------------------------------------
        # 2.4. Линеаризация зависимости
        # ------------------------------------------------------------------
        continuous_candidates = []
        for numeric_feature in predictor_numeric_features:
            if df[numeric_feature].nunique(dropna=True) >= 15:
                continuous_candidates.append(numeric_feature)

        if continuous_candidates:
            continuous_plot_columns = 3
            continuous_plot_rows = int(
                np.ceil(len(continuous_candidates) / continuous_plot_columns)
            )
            continuous_scatter_figure, continuous_scatter_axes = plt.subplots(
                continuous_plot_rows,
                continuous_plot_columns,
                figsize=(16, max(4, continuous_plot_rows * 3.7)),
                squeeze=False,
            )
            for feature_index, feature_name in enumerate(continuous_candidates):
                scatter_axis = continuous_scatter_axes.flat[feature_index]
                scatter_axis.scatter(
                    df[feature_name],
                    df["SalePrice"],
                    alpha=0.42,
                    s=15,
                    edgecolors="none",
                )
                scatter_axis.set_xlabel(feature_name)
                scatter_axis.set_ylabel("SalePrice")
                scatter_axis.set_title(f"SalePrice от {feature_name}")
            for unused_axis in list(continuous_scatter_axes.flat)[len(continuous_candidates):]:
                unused_axis.set_visible(False)
            continuous_scatter_figure.tight_layout()
            continuous_scatter_html = figure_html(
                continuous_scatter_figure,
                "Диаграммы рассеяния цены продажи относительно непрерывных признаков",
            )
        else:
            continuous_scatter_html = "<p>Непрерывные числовые признаки не найдены.</p>"

        linearization_features = [
            feature_name
            for feature_name in ["LotArea", "GrLivArea"]
            if feature_name in df.columns
        ]
        linearization_rows = []
        linearization_figure, linearization_axes = plt.subplots(
            len(linearization_features),
            2,
            figsize=(13, max(4, 4.2 * len(linearization_features))),
            squeeze=False,
        )

        for feature_index, feature_name in enumerate(linearization_features):
            original_values = pd.to_numeric(
                df[feature_name], errors="coerce"
            ).fillna(0)
            logged_values = np.log1p(original_values.clip(lower=0))
            encoded_feature_name = f"log1p_{feature_name}"
            encoded_df[encoded_feature_name] = logged_values

            linearization_axes[feature_index, 0].scatter(
                original_values, df["SalePrice"], alpha=0.4, s=16
            )
            linearization_axes[feature_index, 0].set_title(
                f"{feature_name}: исходное значение"
            )
            linearization_axes[feature_index, 0].set_xlabel(feature_name)
            linearization_axes[feature_index, 0].set_ylabel("SalePrice")

            linearization_axes[feature_index, 1].scatter(
                logged_values, df["SalePrice"], alpha=0.4, s=16
            )
            linearization_axes[feature_index, 1].set_title(
                f"log(1 + {feature_name})"
            )
            linearization_axes[feature_index, 1].set_xlabel(encoded_feature_name)
            linearization_axes[feature_index, 1].set_ylabel("SalePrice")

            linearization_rows.append(
                {
                    "Признак": feature_name,
                    "Пирсон до": safe_corr(original_values, df["SalePrice"], "pearson"),
                    "Пирсон после log1p": safe_corr(logged_values, df["SalePrice"], "pearson"),
                    "Спирмен до": safe_corr(original_values, df["SalePrice"], "spearman"),
                    "Спирмен после log1p": safe_corr(logged_values, df["SalePrice"], "spearman"),
                    "Асимметрия до": original_values.skew(),
                    "Асимметрия после": logged_values.skew(),
                }
            )

        if linearization_features:
            linearization_figure.tight_layout()
            linearization_html = figure_html(
                linearization_figure,
                "Сравнение зависимостей SalePrice от признаков до и после логарифмирования",
            )
            linearization_table = pd.DataFrame(linearization_rows).set_index("Признак")
        else:
            plt.close(linearization_figure)
            linearization_html = "<p>Признаки для логарифмирования не найдены.</p>"
            linearization_table = pd.DataFrame()

        add_section(
            "2.4. Линеаризация зависимости",
            "<p>Сначала построены диаграммы рассеяния цены продажи относительно "
            "непрерывных числовых признаков. Для подробного сравнения выбраны "
            "LotArea (площадь участка) и GrLivArea (жилая площадь над землёй). "
            "У этих признаков возможна правосторонняя асимметрия: большинство домов "
            "имеет обычную площадь, а очень большие объекты встречаются реже.</p>"
            + continuous_scatter_html
            + linearization_html
            + table_html(linearization_table.round(4), "Численное сравнение до и после log1p")
            + "<p>Применено преобразование z = log(1 + x). Оно сжимает большие значения "
            "и может сделать зависимость цены от площади ближе к линейной. Сравнение "
            "коэффициента Пирсона и графиков показывает, стало ли линейное описание "
            "лучше. Коэффициент Спирмена при строго возрастающем логарифмировании "
            "обычно почти не меняется, потому что порядок наблюдений сохраняется. "
            "Преобразование не гарантирует улучшения — итог оценивается по графикам "
            "и фактически полученным коэффициентам.</p>",
        )

        # ------------------------------------------------------------------
        # 2.5–2.6. Корреляционный анализ Пирсона и Спирмена
        # ------------------------------------------------------------------
        correlation_data = encoded_df.select_dtypes(include=np.number).copy()
        correlation_data = correlation_data.replace([np.inf, -np.inf], np.nan)
        for correlation_column in correlation_data.columns:
            if correlation_data[correlation_column].isna().any():
                correlation_data[correlation_column] = correlation_data[
                    correlation_column
                ].fillna(correlation_data[correlation_column].median())

        pearson_matrix = correlation_data.corr(method="pearson")
        spearman_matrix = correlation_data.corr(method="spearman")

        target_pearson = pearson_matrix["SalePrice"].drop("SalePrice")
        target_spearman = spearman_matrix["SalePrice"].drop("SalePrice")
        target_correlation_table = pd.DataFrame(
            {
                "Пирсон": target_pearson,
                "Спирмен": target_spearman,
            }
        )
        target_correlation_table["Разница по модулю"] = (
            target_correlation_table["Пирсон"]
            - target_correlation_table["Спирмен"]
        ).abs()
        target_correlation_table["|Спирмен| для сортировки"] = (
            target_correlation_table["Спирмен"].abs()
        )
        target_correlation_table = target_correlation_table.sort_values(
            "|Спирмен| для сортировки", ascending=False
        ).drop(columns="|Спирмен| для сортировки")

        selected_for_heatmap = target_correlation_table.head(24).index.tolist()
        selected_for_heatmap = selected_for_heatmap + ["SalePrice"]
        pearson_heatmap_data = pearson_matrix.loc[
            selected_for_heatmap, selected_for_heatmap
        ]
        spearman_heatmap_data = spearman_matrix.loc[
            selected_for_heatmap, selected_for_heatmap
        ]

        heatmap_figure, heatmap_axes = plt.subplots(1, 2, figsize=(22, 10))
        sns.heatmap(
            pearson_heatmap_data,
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            center=0,
            ax=heatmap_axes[0],
            cbar=True,
            annot=False,
        )
        heatmap_axes[0].set_title("Матрица корреляции Пирсона")
        sns.heatmap(
            spearman_heatmap_data,
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            center=0,
            ax=heatmap_axes[1],
            cbar=True,
            annot=False,
        )
        heatmap_axes[1].set_title("Матрица корреляции Спирмена")
        heatmap_figure.tight_layout()

        largest_difference_table = target_correlation_table.sort_values(
            "Разница по модулю", ascending=False
        ).head(15)

        add_section(
            "2.5. Корреляционный анализ",
            "<p>После кодирования категорий и создания новых признаков рассчитаны "
            "корреляции между числовыми столбцами итогового признакового пространства. "
            "Коэффициент Пирсона описывает линейную связь, а коэффициент Спирмена — "
            "монотонную связь по рангам.</p>"
            + table_html(
                target_correlation_table.head(25).round(3),
                "Связь признаков с SalePrice: Пирсон и Спирмен",
                max_rows=30,
            )
            + "<p><b>2.5.1. Коэффициент корреляции Пирсона.</b> Пирсон принимает "
            "значения от −1 до +1. Положительное значение означает, что при "
            "увеличении одного признака цена обычно увеличивается; отрицательное — "
            "что цена обычно уменьшается. Чем ближе модуль к 1, тем сильнее линейная связь.</p>"
            + "<p><b>2.5.2. Коэффициент корреляции Спирмена.</b> Спирмен сравнивает "
            "ранги наблюдений. Он оценивает монотонную связь и может лучше отражать "
            "зависимость, которая не является строго линейной.</p>",
        )

        add_section(
            "2.6. Сравнение коэффициентов корреляции",
            figure_html(
                heatmap_figure,
                "Матрицы корреляций Пирсона и Спирмена для наиболее связанных с SalePrice признаков",
            )
            + table_html(
                largest_difference_table.round(3),
                "Признаки с наибольшим расхождением Пирсона и Спирмена",
            )
            + "<p>Для читаемости тепловых карт на них показаны SalePrice и 24 признака "
            "с наибольшей по модулю корреляцией Спирмена с целевой переменной. Полные "
            "матрицы рассчитаны для всех числовых признаков после кодирования и "
            "конструирования, а таблица выше показывает связи каждого признака с ценой.</p>"
            + "<p>Если Пирсон и Спирмен близки, связь может быть близка к линейной. "
            "Если Спирмен заметно выше по модулю, возможна монотонная, но нелинейная "
            "зависимость. Корреляция не доказывает причинно-следственную связь.</p>",
        )

        # ------------------------------------------------------------------
        # 2.7. Масштабирование признаков
        # ------------------------------------------------------------------
        scale_comparison_features = [
            feature_name
            for feature_name in ["LotArea", "GrLivArea", "TotalSF"]
            if feature_name in encoded_df.columns
        ]
        if len(scale_comparison_features) < 2:
            raise ValueError(
                "Для сравнения масштабирования требуются как минимум LotArea "
                "и GrLivArea в наборе данных."
            )

        scaling_methods = {
            "StandardScaler": StandardScaler(),
            "MinMaxScaler": MinMaxScaler(),
            "RobustScaler": RobustScaler(),
        }
        scaling_stat_rows = []
        scaling_visual_figure, scaling_visual_axes = plt.subplots(
            len(scale_comparison_features),
            4,
            figsize=(17, max(4.0, len(scale_comparison_features) * 3.8)),
            squeeze=False,
        )

        for scale_feature_index, scale_feature_name in enumerate(scale_comparison_features):
            original_feature_values = encoded_df[scale_feature_name].astype(float)
            scaling_visual_axes[scale_feature_index, 0].hist(
                original_feature_values,
                bins=30,
                density=True,
                histtype="step",
                linewidth=1.6,
            )
            scaling_visual_axes[scale_feature_index, 0].set_title(
                f"{scale_feature_name}: до"
            )
            scaling_visual_axes[scale_feature_index, 0].set_ylabel("Плотность")

            for method_index, (method_name, scaler_object) in enumerate(
                scaling_methods.items(), start=1
            ):
                transformed_values = scaler_object.fit_transform(
                    original_feature_values.to_numpy().reshape(-1, 1)
                ).ravel()
                scaling_visual_axes[scale_feature_index, method_index].hist(
                    transformed_values,
                    bins=30,
                    density=True,
                    histtype="step",
                    linewidth=1.6,
                )
                scaling_visual_axes[scale_feature_index, method_index].set_title(
                    f"{scale_feature_name}: {method_name}"
                )
                scaling_visual_axes[scale_feature_index, method_index].set_ylabel(
                    "Плотность"
                )

                scaling_stat_rows.append(
                    {
                        "Признак": scale_feature_name,
                        "Метод": method_name,
                        "Среднее": np.mean(transformed_values),
                        "Медиана": np.median(transformed_values),
                        "Стандартное отклонение": np.std(transformed_values, ddof=1),
                        "Минимум": np.min(transformed_values),
                        "Максимум": np.max(transformed_values),
                    }
                )

            scaling_stat_rows.append(
                {
                    "Признак": scale_feature_name,
                    "Метод": "До масштабирования",
                    "Среднее": original_feature_values.mean(),
                    "Медиана": original_feature_values.median(),
                    "Стандартное отклонение": original_feature_values.std(),
                    "Минимум": original_feature_values.min(),
                    "Максимум": original_feature_values.max(),
                }
            )

        scaling_visual_figure.tight_layout()
        scaling_statistics = pd.DataFrame(scaling_stat_rows).set_index(
            ["Признак", "Метод"]
        ).round(3)

        # Для финального набора масштабируем непрерывные числовые признаки и
        # созданные площадные/возрастные характеристики. SalePrice не масштабируем.
        scaling_columns = []
        for candidate_feature in continuous_candidates + [
            "TotalSF", "HouseAge", "RemodAge", "TotalPorchSF",
            "log1p_LotArea", "log1p_GrLivArea",
        ]:
            if (
                candidate_feature in encoded_df.columns
                and candidate_feature != "SalePrice"
                and candidate_feature not in scaling_columns
                and pd.api.types.is_numeric_dtype(encoded_df[candidate_feature])
            ):
                scaling_columns.append(candidate_feature)

        final_scaled_df = encoded_df.copy()
        selected_scaler = RobustScaler()
        if scaling_columns:
            final_scaled_df[scaling_columns] = selected_scaler.fit_transform(
                final_scaled_df[scaling_columns].astype(float)
            )

        encoded_output_path = data_directory / "ames_housing_lab2_encoded.csv"
        scaled_output_path = data_directory / "ames_housing_lab2_scaled.csv"
        encoded_df.to_csv(encoded_output_path, index=False)
        final_scaled_df.to_csv(scaled_output_path, index=False)

        scaling_application_table = pd.DataFrame(
            {
                "Показатель": [
                    "Количество столбцов до кодирования",
                    "Количество столбцов после кодирования и создания признаков",
                    "Количество признаков, масштабированных RobustScaler",
                    "SalePrice масштабировался",
                ],
                "Значение": [
                    df.shape[1],
                    encoded_df.shape[1],
                    len(scaling_columns),
                    "Нет — целевая переменная сохранена в исходных единицах",
                ],
            }
        )

        add_section(
            "2.7. Масштабирование признаков",
            "<p>Для сравнения выбраны LotArea, GrLivArea и TotalSF. Их значения "
            "измеряются в квадратных футах и имеют существенно больший числовой масштаб, "
            "чем порядковые признаки и бинарные индикаторы. Для каждого признака "
            "применены StandardScaler, MinMaxScaler и RobustScaler.</p>",
        )

        add_section(
            "2.7.1. Сравнение способов масштабирования",
            figure_html(
                scaling_visual_figure,
                "Плотности распределений до и после трёх методов масштабирования",
            )
            + table_html(scaling_statistics, "Статистики до и после масштабирования", max_rows=40)
            + "<p><b>StandardScaler</b> центрирует данные относительно среднего и "
            "делит на стандартное отклонение. <b>MinMaxScaler</b> переводит значения "
            "в диапазон от 0 до 1, но чувствителен к экстремальным наблюдениям. "
            "<b>RobustScaler</b> использует медиану и межквартильный размах, поэтому "
            "меньше зависит от выбросов.</p>"
            + "<p><b>Выбран RobustScaler.</b> В Ames Housing есть асимметричные площади "
            "и экстремальные значения. Поэтому медиана и межквартильный размах дают "
            "более устойчивую основу для масштабирования. Метод применён к непрерывным "
            "числовым признакам и новым количественным характеристикам. Бинарные "
            "индикаторы и One-Hot-столбцы не масштабировались, поскольку уже имеют "
            "значения 0/1. Целевая переменная SalePrice также оставлена без изменений.</p>"
            + table_html(scaling_application_table, "Итоговое применение выбранного метода")
            + f"<p><b>Файл кодированных признаков:</b> {html.escape(str(encoded_output_path))}</p>"
            + f"<p><b>Файл масштабированных признаков:</b> {html.escape(str(scaled_output_path))}</p>",
        )

        # ------------------------------------------------------------------
        # Заключение и стили отчёта
        # ------------------------------------------------------------------
        conclusion_html = (
            "<p>В лабораторной работе выполнен разведочный анализ Ames Housing — "
            "набора данных о проданных домах. Целевая переменная SalePrice отражает "
            "цену продажи.</p>"
            "<ol>"
            "<li>Изучены типы признаков, размеры таблицы, описательные статистики "
            "и частоты категорий.</li>"
            "<li>Категориальные признаки закодированы с учётом их смысла: "
            "бинарные — в 0/1, порядковые — порядковыми кодами, номинальные — One-Hot.</li>"
            "<li>Созданы новые характеристики: TotalSF, TotalBath, HouseAge, "
            "RemodAge и TotalPorchSF.</li>"
            "<li>Построены диаграммы рассеяния и проверено логарифмическое "
            "преобразование площадей LotArea и GrLivArea.</li>"
            "<li>Рассчитаны матрицы корреляции Пирсона и Спирмена и изучены "
            "связи признаков с SalePrice.</li>"
            "<li>Сопоставлены StandardScaler, MinMaxScaler и RobustScaler. "
            "Для итогового набора выбран RobustScaler.</li>"
            "</ol>"
            "<p>Получены два файла: кодированный набор признаков и набор с "
            "масштабированными непрерывными признаками. SalePrice сохранён "
            "в исходных денежных единицах.</p>"
        )
        add_section("Заключение по лабораторной работе №2", conclusion_html)

        style = """
        <style>
          .ames-lab2-report {font-family: Arial, sans-serif; color: #202124; line-height: 1.5;}
          .ames-lab2-report h1 {font-size: 1.7rem; margin: 0 0 1rem;}
          .ames-lab2-report h2 {font-size: 1.35rem; margin: 1.8rem 0 .7rem; padding-bottom: .35rem; border-bottom: 1px solid #ddd;}
          .ames-lab2-report h3 {font-size: 1.05rem; margin: 1rem 0 .5rem;}
          .ames-lab2-report section {margin-bottom: 1.5rem;}
          .ames-lab2-report p {margin: .45rem 0;}
          .ames-lab2-report .data-table {border-collapse: collapse; width: 100%; font-size: .86rem; margin: .5rem 0 1rem; display: block; overflow-x: auto;}
          .ames-lab2-report .data-table th, .ames-lab2-report .data-table td {border: 1px solid #ddd; padding: 6px 9px; text-align: left; vertical-align: top;}
          .ames-lab2-report .data-table th {background: #f2f4f7; font-weight: 600;}
          .ames-lab2-report .chart {margin: .8rem 0 1.2rem;}
          .ames-lab2-report .chart img {max-width: 100%; height: auto;}
          .ames-lab2-report code {background: #f3f4f6; padding: 1px 4px; border-radius: 3px;}
        </style>
        """
        return (
            '<div class="ames-lab2-report">'
            + style
            + "<h1>Лабораторная работа №2. Разведочный анализ данных Ames Housing</h1>"
            + "".join(sections)
            + "</div>"
        )

    mo.Html(build_report())
    return


if __name__ == "__main__":
    app.run()
