import pandas as pd
import streamlit as st

st.title("Предсказания цены Airbnb London")
st.caption("Сравнение базовой и новой выборок")

base_file = st.file_uploader("Базовая выборка", type=["csv"])
new_file = st.file_uploader("Новая выборка", type=["csv"])

if base_file is None or new_file is None:
    st.info("Загрузите оба CSV, например, predictions/june.csv и predictions/september.csv")
    st.stop()

base = pd.read_csv(base_file)
new = pd.read_csv(new_file)

c1, c2 = st.columns(2)
c1.metric("Объектов в базовой", len(base))
c2.metric("Объектов в новой", len(new))

st.subheader("Статистики предсказаний, GBP")
stats = pd.DataFrame({
    "base": base["prediction"].describe(),
    "new": new["prediction"].describe(),
})
st.dataframe(stats)

# взяла одинаковые интервалы и доли, как на семинаре
st.subheader("Распределение предсказаний, доля объектов")
bins = [0, 50, 100, 150, 200, 300, 500, 1000, 2000]
hist = pd.DataFrame({
    "base": pd.cut(base["prediction"], bins).value_counts(normalize=True, sort=False),
    "new": pd.cut(new["prediction"], bins).value_counts(normalize=True, sort=False),
})
hist.index = hist.index.astype(str)
# sort=False, а то Streamlit сортировал интервалы как текст: (100, 150] раньше (50, 100]
st.bar_chart(hist, stack=False, sort=False)

st.subheader("Средний прогноз по типу жилья, GBP")
by_room = pd.DataFrame({
    "base": base.groupby("room_type")["prediction"].mean(),
    "new": new.groupby("room_type")["prediction"].mean(),
})
st.bar_chart(by_room, stack=False)
