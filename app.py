import streamlit as st
from PIL import Image
import os
import hashlib
import folium
from streamlit_folium import st_folium
import pandas as pd
import altair as alt

from utils import load_model, load_cities_and_coords, load_unesco_data, predict_location

# Конфигурация страницы
st.set_page_config(page_title="GeoLocate AI", layout="wide")

# Боковая панель: Настройки
st.sidebar.header("Настройки ядра")
model_checkpoint = st.sidebar.selectbox(
    "Чекпоинт модели",
    ["geolocal/StreetCLIP", "openai/clip-vit-large-patch14"],
    index=0
)

pop_filter = st.sidebar.selectbox(
    "Минимальное население",
    ["Все города", "Более 50 000", "Более 100 000", "Более 500 000", "Более 1 000 000"],
    index=2
)

# Инициализация модели
model, processor = load_model(model_checkpoint)
unesco_df = load_unesco_data()

# Инициализация session_state
if 'results' not in st.session_state: st.session_state.results = None
if 'image_hash' not in st.session_state: st.session_state.image_hash = None
if 'last_pop_filter' not in st.session_state: st.session_state.last_pop_filter = pop_filter
if 'last_model' not in st.session_state: st.session_state.last_model = model_checkpoint

# СБРОС
if pop_filter != st.session_state.last_pop_filter or model_checkpoint != st.session_state.last_model:
    st.session_state.results = None
    st.session_state.image_hash = None
    st.session_state.last_pop_filter = pop_filter
    st.session_state.last_model = model_checkpoint

pop_values = {"Все города": 0, "Более 50 000": 50000, "Более 100 000": 100000,
              "Более 500 000": 500000, "Более 1 000 000": 1000000}

cities_by_country, city_to_coord, city_to_region = load_cities_and_coords(min_population=pop_values[pop_filter])

if cities_by_country is None:
    st.error("Ошибка: База worldcities.csv не найдена.")
    st.stop()

st.title("Определение местоположения по фото")

use_examples = st.sidebar.checkbox("Примеры", value=False)
os.makedirs("examples", exist_ok=True)

if use_examples:
    examples = [f for f in os.listdir("examples") if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    selected = st.sidebar.selectbox("Выберите файл", examples) if examples else None
    image = Image.open(f"examples/{selected}") if selected else None
else:
    uploaded = st.file_uploader("Загрузите фото", type=["jpg", "jpeg", "png"])
    image = Image.open(uploaded) if uploaded else None

if image:
    img_bytes = image.tobytes()
    current_hash = hashlib.md5(img_bytes).hexdigest()

    if current_hash != st.session_state.image_hash or st.session_state.results is None:
        with st.spinner("Анализ контента..."):
            res = predict_location(image, model, processor, cities_by_country, city_to_coord, city_to_region, unesco_df)
            st.session_state.results = res
            st.session_state.image_hash = current_hash

    res = st.session_state.results

    # 1. СТАТУС И ЦВЕТ
    is_error = "error" in res
    if is_error:
        border_color = "#dc3545"
    else:
        source_colors = {
            "EXIF Metadata": "#28a745",
            "UNESCO Landmark": "#ffc107",
            "AI Prediction": "#007bff",
            "AI Prediction (Landmark rejected as outlier)": "#dc6464"
        }
        border_color = source_colors.get(res['source'], "#007bff")

    # 2. ФОТО
    col_top_left, col_top_right = st.columns([0.65, 0.35])

    with col_top_left:
        st.markdown(
            f"""<style>.stImage {{ border: 5px solid {border_color}; border-radius: 10px; padding: 3px; }}</style>""",
            unsafe_allow_html=True)
        if is_error:
            st.error(res["error"])
        else:
            st.success(f"Анализ завершён: {res['source']}")
        st.image(image, width='stretch')

    # 3. ЕСЛИ ГАЛЛЮЦИНАЦИЯ - ОСТАНАВЛИВАЕМ
    if is_error:
        st.stop()

    # 4. РЕЗУЛЬТАТЫ
    with col_top_right:
        st.metric("Страна", f"{res['country']} ({res['country_conf']:.1%})")
        st.write(f"**Регион:** {res['region']}")
        st.metric("Город", f"{res['city']} ({res['city_conf']:.1%})")
        if res.get('landmark'):
            st.warning(f"**ЮНЕСКО:** {res['landmark']} ({res['landmark_conf']:.1%})")
        st.write("---")
        st.subheader("Топ-3 города")
        for i, (city_name, conf) in enumerate(res['top_cities'], 1):
            st.write(f"**{i}. {city_name}** — {conf:.1%}")

    st.divider()

    # ГРАФИКИ
    col_charts_left, col_charts_right = st.columns([0.45, 0.55])
    with col_charts_left:
        st.subheader("Анализ признаков")
        sem_list = [{"Признак": k, "Значение": v['label'], "Уверенность": v['conf']}
                    for k, v in res['semantics'].items() if k != "Image Context"]
        df_sem = pd.DataFrame(sem_list)
        sem_chart = alt.Chart(df_sem).mark_bar().encode(
            x=alt.X('Уверенность', scale=alt.Scale(domain=[0, 1])),
            y=alt.Y('Признак', sort='-x'),
            color=alt.Color('Уверенность', scale=alt.Scale(scheme='blues')),
            tooltip=['Значение', 'Уверенность']
        ).properties(height=300)
        st.altair_chart(sem_chart, width='stretch')

    with col_charts_right:
        st.subheader("Топ-5 стран")
        top5_data = sorted(res['country_probs'].items(), key=lambda x: x[1], reverse=True)[:5]
        df_top = pd.DataFrame(top5_data, columns=["Страна", "Вероятность"])
        country_chart = alt.Chart(df_top).mark_bar(color='#1f77b4').encode(
            x=alt.X('Страна', sort='-y'),
            y=alt.Y('Вероятность', scale=alt.Scale(domain=[0, 1])),
            tooltip=['Страна', 'Вероятность']
        ).properties(height=300)
        st.altair_chart(country_chart, width='stretch')

    # КАРТА
    st.divider()
    st.subheader("📍 Местоположение на карте")
    lat, lon = res['lat'], res['lon']
    dyn_radius = 100 if res['source'] == "EXIF Metadata" else 5000 - (res['city_conf'] * 4500)
    zoom = 15 if (res['city_conf'] > 0.6 or res['source'] == "EXIF Metadata") else 12

    m = folium.Map(location=[lat, lon], zoom_start=zoom, tiles="CartoDB positron")

    folium.Marker(
        location=[lat, lon],
        popup=f"Локация: {res['city']}",
        icon=folium.Icon(color="red", icon="info-sign")
    ).add_to(m)

    folium.Circle([lat, lon], radius=dyn_radius, color="#FF0000", fill=True, fill_opacity=0.1).add_to(m)

    map_key = f"map_{st.session_state.image_hash}_{model_checkpoint}"
    st_folium(m, width="100%", height=500, returned_objects=[], key=map_key)

    # ВЕРИФИКАЦИЯ
    st.subheader("Инструменты верификации")
    g_link = f"https://www.google.com/maps/@?api=1&map_action=panoid&viewpoint={lat},{lon}"
    y_link = f"https://yandex.ru/maps/?ll={lon}%2C{lat}&z=17&l=stv%2Csta"

    suffix = " (Точное)" if res['source'] == "EXIF Metadata" else " (Центр)"
    v_col1, v_col2 = st.columns(2)
    with v_col1:
        st.link_button(f"Google Street View{suffix}", g_link, width='stretch')
    with v_col2:
        st.link_button(f"Яндекс Панорамы{suffix}", y_link, width='stretch')

else:
    st.info("Загрузите фото для начала")