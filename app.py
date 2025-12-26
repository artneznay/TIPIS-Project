import streamlit as st
import pandas as pd
import joblib

# 1. Загрузка модели
try:
    model = joblib.load('movie_classifier_model.pkl')
except FileNotFoundError:
    st.error("Файл модели не найден. Пожалуйста, сначала запустите Jupyter Notebook для обучения модели.")
    st.stop()

# 2. Настройка страницы
st.title("🎬 Классификатор Успешности Фильмов")
st.markdown("""
Это приложение предсказывает, будет ли фильм иметь **высокий рейтинг (>= 7.0)** на основе бюджета, длительности и популярности.
""")

# 3. Боковая панель для выбора режима
app_mode = st.sidebar.selectbox("Выберите режим:", ["Ручной ввод", "Загрузка CSV"])

# --- РЕЖИМ 1: РУЧНОЙ ВВОД ---
if app_mode == "Ручной ввод":
    st.header("Введите параметры фильма")
    
    # Поля ввода
    budget = st.number_input("Бюджет фильма ($)", min_value=0, value=1000000, step=10000)
    runtime = st.slider("Длительность (минуты)", min_value=10, max_value=300, value=90)
    popularity = st.number_input("Индекс популярности", min_value=0.0, value=5.0, step=0.1)
    
    if st.button("Предсказать"):
        # Создаем датафрейм из введенных данных (порядок колонок важен!)
        input_data = pd.DataFrame({
            'budget': [budget],
            'runtime': [runtime],
            'popularity': [popularity]
        })
        
        # Предсказание
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1] # Вероятность класса 1
        
        st.subheader("Результат:")
        if prediction == 1:
            st.success(f"🌟 Это будет отличный фильм! (Вероятность: {probability:.2%})")
        else:
            st.warning(f"📉 Скорее всего, рейтинг будет средним или низким. (Вероятность успеха: {probability:.2%})")

# --- РЕЖИМ 2: ЗАГРУЗКА CSV ---
elif app_mode == "Загрузка CSV":
    st.header("Пакетное предсказание из файла")
    
    uploaded_file = st.file_uploader("Загрузите CSV файл (должен содержать колонки budget, runtime, popularity)", type=["csv"])
    
    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
            
            # Проверка наличия нужных колонок
            required_cols = ['budget', 'runtime', 'popularity']
            if not all(col in data.columns for col in required_cols):
                st.error(f"В файле отсутствуют необходимые колонки: {required_cols}")
            else:
                # Берем только нужные колонки и чистим
                X_batch = data[required_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
                
                # Предсказания
                predictions = model.predict(X_batch)
                
                # Добавляем результат к данным
                data['Prediction'] = predictions
                data['Result_Text'] = data['Prediction'].apply(lambda x: "High Rating" if x == 1 else "Low/Avg Rating")
                
                st.write("Первые 5 результатов:")
                st.dataframe(data.head())
                
                # Кнопка скачивания результата
                csv = data.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Скачать результаты",
                    data=csv,
                    file_name='predictions.csv',
                    mime='text/csv',
                )
        except Exception as e:
            st.error(f"Ошибка при чтении файла: {e}")