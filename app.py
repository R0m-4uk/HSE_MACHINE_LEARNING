import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Оценка автомобиля", page_icon="🚘", layout="wide")


@st.cache_resource
def load_model():
    with (ROOT / "car_price.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def training_data():
    raw = pd.read_csv(ROOT / "data" / "cars_train.csv")
    return raw.drop_duplicates(subset=raw.columns.drop("selling_price"))


model = load_model()
cars = training_data()
prep = model.named_steps["prepare"]
num_features = list(prep.transformers_[0][2])
cat_features = list(prep.transformers_[1][2])
medians = dict(zip(num_features, prep.named_transformers_["num"][0].statistics_))
names = {
    "year": "Год выпуска", "km_driven": "Пробег, км", "mileage": "Экономичность, км/л или км/кг",
    "engine": "Объём двигателя, см³", "max_power": "Мощность, bhp", "fuel": "Топливо",
    "seller_type": "Продавец", "transmission": "Коробка передач", "owner": "История владения",
    "seats": "Число мест",
}
translations = {"Diesel": "Дизель", "Petrol": "Бензин", "LPG": "Сжиженный газ", "CNG": "Сжатый газ",
                "Individual": "Частное лицо", "Dealer": "Дилер", "Trustmark Dealer": "Сертифицированный дилер",
                "Automatic": "Автоматическая", "Manual": "Механическая", "First Owner": "Первый владелец",
                "Second Owner": "Второй владелец", "Third Owner": "Третий владелец",
                "Fourth & Above Owner": "Четвёртый или последующий владелец", "Test Drive Car": "Тест-драйв"}

st.title("Оценка подержанного автомобиля")
estimate, data_tab, weights_tab = st.tabs(["Прогноз", "Объявления", "Коэффициенты"])
with estimate:
    st.caption("Прогноз в индийских рупиях по объявлениям о машинах 1983–2020 годов выпуска.")
    with st.form("estimate_price"):
        left, right = st.columns(2)
        left.subheader("Характеристики")
        right.subheader("Комплектация и продажа")
        row = {}
        for key in num_features:
            with left:
                if key in {"year", "km_driven", "engine"}:
                    row[key] = st.number_input(names[key], min_value=1886 if key == "year" else 0,
                                               value=int(medians[key]), step=1)
                else:
                    row[key] = st.number_input(names[key], min_value=0.0, value=float(medians[key]), step=0.1)
        with right:
            for key, levels in zip(cat_features, prep.named_transformers_["cat"].categories_):
                options = list(levels)
                row[key] = st.selectbox(names[key], options, index=options.index(cars[key].mode().iat[0]),
                                        format_func=lambda value: translations.get(value, value))
            seats = prep.named_transformers_["seats"]
            row["seats"] = st.selectbox(names["seats"], [int(x) for x in seats[-1].categories_[0]],
                                        index=list(seats[-1].categories_[0]).index(seats[0].statistics_[0]))
        submitted = st.form_submit_button("Рассчитать цену", type="primary")
    if submitted:
        value = model.predict(pd.DataFrame([row]))[0]
        if value > 0:
            st.metric("Оценка стоимости", f"{value:,.0f} ₹".replace(",", " "), border=True)
        else:
            st.warning("Для этого набора характеристик линейная модель дала неположительную цену. Такой прогноз непригоден для оценки стоимости.")

with data_tab:
    st.subheader("Цены в обучающей выборке")
    st.caption(f"{len(cars):,} объявлений после удаления повторов по описанию автомобиля.".replace(",", " "))
    left, right = st.columns(2)
    fig, ax = plt.subplots(figsize=(6, 4))
    prices = cars["selling_price"]
    ax.hist(prices, bins=np.geomspace(prices.min(), prices.max(), 35), color="#345DA9")
    ax.set_xscale("log")
    ax.set(xlabel="Цена, рупии (логарифмическая шкала)", ylabel="Объявления")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", " ")))
    left.pyplot(fig)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    typical = cars.groupby("transmission")["selling_price"].median()
    ax.bar([translations[k] for k in typical.index], typical.values, color=["#345DA9", "#B36238"])
    ax.set(ylabel="Медианная цена, рупии", xlabel="Коробка передач")
    ax.bar_label(ax.containers[0], labels=[f"{v:,.0f}".replace(",", " ") for v in typical.values], padding=3)
    ax.margins(y=0.15)
    right.pyplot(fig)
    plt.close(fig)

with weights_tab:
    st.subheader("Коэффициенты Ridge")
    st.write("Для числовой характеристики столбец показывает изменение прогноза при росте на одно стандартное отклонение. Для категории — разницу с базовым уровнем при остальных равных признаках.")
    levels = prep.named_transformers_["cat"].categories_
    bases = [translations.get(values[0], values[0]) for values in levels]
    bases.append(str(int(prep.named_transformers_["seats"][-1].categories_[0][0])) + " места")
    st.caption("Базовые уровни — " + ", ".join(bases) + ".")
    coefs = pd.Series(model.named_steps["regressor"].coef_, index=prep.get_feature_names_out()).sort_values()
    def weight_label(key):
        if key in names:
            return names[key]
        for field in [*cat_features, "seats"]:
            if key.startswith(field + "_"):
                level = key[len(field) + 1:]
                return f"{names[field]} · {translations.get(level, level)}"
        return key
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh([weight_label(k) for k in coefs.index], coefs, color=np.where(coefs >= 0, "#345DA9", "#B36238"))
    ax.axvline(0, color="black", linewidth=0.7)
    ax.set_xlabel("Изменение оценки, рупии")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

