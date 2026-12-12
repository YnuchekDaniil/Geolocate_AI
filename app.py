import hashlib
import logging
import os
from dataclasses import replace
from html import escape
from io import BytesIO
from pathlib import Path

import folium
import streamlit as st
from PIL import Image, ImageOps
from streamlit_folium import st_folium

from utils import (
    CITY_LABELS,
    ROOT,
    StreetGeolocator,
    get_exif_coords,
    reference_path,
    streetclip_matches,
)

LOCAL = "Минск и Гродно"
GLOBAL = "Весь мир"
METHODS = {LOCAL: "DINOv2 + VLAD", GLOBAL: "StreetCLIP"}
DEMOS = {
    LOCAL: {
        "Минск": reference_path("Minsk", "1395642024471015"),
        "Гродно": reference_path("Grodno", "1015539486541822"),
    },
    GLOBAL: {
        "Фото из Минска": reference_path("Minsk", "1319678140083394"),
        "Фото из папки examples": ROOT / "examples" / "222.jpg",
        "Сиднейский оперный театр": ROOT / "data/dataset/global_examples_v1/12.jpg",
    },
}
LOGGER = logging.getLogger(__name__)

st.set_page_config(page_title="GeoLocate AI", page_icon="🌐", layout="wide")
st.html(Path(__file__).with_name("ui.css"))


@st.cache_resource(show_spinner=False)
def local_geolocator():
    from models.belarus_v2 import BelarusGeolocator, RELEASE
    from models.dense_belarus import DenseBelarusGeolocator, RELEASE as DENSE_RELEASE
    from models.finetuned_retrieval import LearnedBelarusGeolocator, RELEASE as LEARNED_RELEASE
    from models.geolocator import LocalGeolocator

    if DENSE_RELEASE.is_file() and RELEASE.is_file():
        if LEARNED_RELEASE.is_file():
            from models.local_words import WORD_INDEX

            if WORD_INDEX.is_file():
                from models.fused_belarus_geolocator import FusedBelarusGeolocator, RELEASE as FUSION_RELEASE

                if os.getenv("GEOLOCATE_SPATIAL_FUSION", "1") != "0" and FUSION_RELEASE.is_file():
                    try:
                        return FusedBelarusGeolocator()
                    except (OSError, ValueError, KeyError, RuntimeError):
                        LOGGER.exception("Не удалось открыть совместный индекс поиска")
                return LearnedBelarusGeolocator()
        return DenseBelarusGeolocator()
    return BelarusGeolocator() if RELEASE.is_file() else LocalGeolocator()


street_geolocator = st.cache_resource(StreetGeolocator, show_spinner=False)


@st.cache_resource(show_spinner=False)
def unesco_lookup():
    from models.streetclip_unesco import UnescoLookup

    return UnescoLookup(street_geolocator().encode_text)


def analyze(image, mode, city_hint=None, *, read_signs=False, read_landmarks=False, extra_images=()):
    if mode == LOCAL:
        engine = local_geolocator()
        if extra_images:
            if not hasattr(engine, "locate_sequence"):
                raise ValueError("Совместный поиск требует полного локального индекса")
            location = engine.locate_sequence((image, *extra_images), city_hint=city_hint)
        else:
            location = engine.locate(image, city_hint=city_hint)
        method = METHODS[LOCAL]
        if city_hint is None and hasattr(engine, "fusion"):
            method += " · EigenPlaces"
            if engine.salad is not None:
                method += " · уточнение SALAD"
        return replace(location, method=method)

    engine = street_geolocator()
    location, query = engine.locate(image)
    if read_signs and not location.method:
        from models.streetclip_ocr import OCRPlaceLookup, ocr_lines

        location = OCRPlaceLookup(engine.catalog).rank(ocr_lines(image, zoom=True), location)
    location = engine.assess_support(query, engine.assess_region(query, location))
    if read_landmarks:
        try:
            location = replace(location, unesco=unesco_lookup().suggest(query, location))
        except (OSError, ValueError, ImportError):
            LOGGER.exception("Не удалось прочитать каталог ЮНЕСКО")
    if location.alternatives:
        from models.streetclip_alternatives import resolve

        location = replace(location, alternative_cities=tuple(
            (label, place.latitude, place.longitude)
            for label in location.alternatives if (place := resolve(engine, label)) is not None
        ))
    if not location.method and location.country == "Belarus" and location.city.casefold() in {"minsk", "grodno", "hrodna"}:
        try:
            return replace(location, matches=streetclip_matches(engine.visual_index, query, location))
        except (OSError, ValueError, KeyError):
            LOGGER.exception("Не удалось открыть индекс фотографий StreetCLIP")
    return location


def read_photo(content):
    with Image.open(BytesIO(content), formats=["JPEG", "PNG"]) as source:
        if source.width * source.height > 32_000_000:
            raise ValueError("Размер фотографии превышает 32 мегапикселя.")
        gps = get_exif_coords(source)
        return ImageOps.exif_transpose(source).convert("RGB"), gps


def render_map(location, title, key, *, show_areas=False, show_cities=False):
    point = [location.latitude, location.longitude]
    result_map = folium.Map(
        location=point,
        zoom_start=12,
        tiles="OpenStreetMap",
        scrollWheelZoom=False,
        control_scale=True,
    )
    folium.Marker(
        point,
        tooltip="Оценка модели",
        popup=folium.Popup(escape(title), max_width=240),
        icon=folium.Icon(color="darkgreen", icon="map-marker"),
    ).add_to(result_map)

    points = [point]
    if location.unesco is not None:
        unesco = location.unesco
        position = (unesco.latitude, unesco.longitude)
        points.append(position)
        folium.Marker(position, tooltip="Возможный объект ЮНЕСКО",
                      popup=folium.Popup(escape(unesco.name), max_width=270),
                      icon=folium.Icon(color="purple", icon="star")).add_to(result_map)
    if show_areas:
        for number, area in enumerate(location.alternative_areas, 1):
            points.append(area)
            folium.Circle(
                area, radius=1000, color="#624298", weight=3, dash_array="7 5", fill=True, fill_opacity=.12,
                tooltip=f"Зона для проверки {number}",
                popup=folium.Popup(f"Зона {number} · {area[0]:.5f}°, {area[1]:.5f}°", max_width=240),
            ).add_to(result_map)
    if show_cities:
        for label, latitude, longitude in location.alternative_cities:
            position = (latitude, longitude)
            points.append(position)
            folium.Marker(
                position, tooltip=escape(label),
                popup=folium.Popup(f"{escape(label)}<br>Координаты центра города", max_width=240),
                icon=folium.Icon(color="blue", icon="map-marker"),
            ).add_to(result_map)
    for number, match in enumerate(location.matches, 1):
        position = [match.latitude, match.longitude]
        points.append(position)
        folium.Marker(
            position,
            icon=folium.DivIcon(
                icon_size=(22, 22), icon_anchor=(11, 11),
                html=(
                    '<span style="display:grid;place-items:center;width:22px;height:22px;box-sizing:border-box;'
                    'border:2px solid #075d55;border-radius:50%;background:#a8ebd3;color:#063c37;'
                    f'font:700 12px sans-serif">{number}</span>'
                ),
            ),
            tooltip=f"Фото {number}",
            popup=folium.Popup(
                f'<a href="{escape(match.url, quote=True)}" target="_blank" rel="noopener noreferrer">'
                f'Фото {number} в Mapillary</a>', max_width=210
            ),
        ).add_to(result_map)

    if len(points) > 1:
        result_map.fit_bounds(points, padding=(28, 28), max_zoom=15)
    map_key = f"{key}_areas" if show_areas else f"{key}_cities" if show_cities else key
    st_folium(result_map, key=map_key, height=390, use_container_width=True,
              returned_objects=[])


@st.cache_data(show_spinner=False, max_entries=60)
def gallery_image(path):
    with Image.open(path) as photo:
        thumbnail = ImageOps.fit(ImageOps.exif_transpose(photo).convert("RGB"), (480, 300))
        output = BytesIO()
        thumbnail.save(output, "JPEG", quality=88)
        return output.getvalue()


def render_gallery(location, mode):
    st.subheader("Похожие фотографии")
    if not location.matches:
        if mode == GLOBAL:
            st.caption("Локальная галерея Mapillary доступна для Минска и Гродно.")
        else:
            st.caption("Файлы найденных кадров отсутствуют в локальном архиве.")
        return

    st.caption("Кадры Mapillary из разных серий. Номера соответствуют меткам на карте.")
    for start in range(0, len(location.matches), 3):
        columns = st.columns(3)
        for number, (column, match) in enumerate(zip(columns, location.matches[start:start + 3]), start + 1):
            with column:
                try:
                    st.image(gallery_image(match.path), width="stretch")
                except (OSError, ValueError):
                    st.caption("Локальный файл кадра недоступен.")
                st.link_button(f"Фото {number} ↗", match.url, width="stretch")


def render_result(location, mode, gps, key, *, read_landmarks=False):
    city = CITY_LABELS.get(location.city, location.city)
    country = "Беларусь" if location.country == "Belarus" else location.country
    title = f"{city}, {country}"
    st.caption(location.method or METHODS[mode])
    st.subheader(title)
    if mode == GLOBAL:
        st.caption("Координаты по геометрически совпавшим уличным снимкам." if location.method
                   else "Координаты центра города из справочника WorldCities.")
        if location.regional_retrieval:
            st.caption("Город выбран по сходству с уличными кадрами из разных серий.")
        if location.region:
            label = "Регион выбранного города" if location.region_estimate else "Регион по справочнику"
            st.write(f"{label} — {location.region}")
        if location.region_estimate:
            st.caption(f"Возможный регион по фото — {location.region_estimate}.")
        if location.country_supported is False and location.city_supported is False:
            st.warning("Страна и город по этому снимку неоднозначны. Проверьте варианты на карте.")
        elif location.country_supported is False:
            st.warning("Страна по этому снимку неоднозначна. Проверьте варианты на карте.")
        elif location.city_supported is False:
            st.warning("Город по этому снимку неоднозначен. Проверьте варианты на карте.")
        if location.alternatives:
            st.caption("Другие варианты поиска: " + " · ".join(location.alternatives))
        if location.text_evidence:
            st.text(f"Надпись, учтённая в поиске: {location.text_evidence}")
        if location.unesco is not None:
            st.caption(f"Возможный объект ЮНЕСКО · {location.unesco.name}")
            st.link_button("Карточка объекта ЮНЕСКО ↗", location.unesco.url)
        elif read_landmarks:
            st.caption("По каталогу ЮНЕСКО нет уверенного совпадения.")
    else:
        if location.sequence_count > 1:
            st.caption(f"Местоположение первого кадра. Проверено по {location.sequence_count} снимкам.")
        else:
            st.caption("Приблизительная оценка координат по визуальным признакам снимка.")

    latitude, longitude = st.columns(2)
    latitude.metric("Широта", f"{location.latitude:.5f}°", border=True)
    longitude.metric("Долгота", f"{location.longitude:.5f}°", border=True)

    show_areas = False
    show_cities = False
    if mode == LOCAL and location.alternative_areas:
        show_areas = st.toggle("Показать альтернативные зоны", value=not location.geometrically_verified,
                               key=f"{key}_show_areas",
                               help="Сравните снимок с эталонными кадрами из зон, отмеченных пунктиром.")
    if mode == GLOBAL and location.alternative_cities:
        show_cities = st.toggle("Показать другие города на карте", key=f"{key}_show_cities")
    render_map(location, title, key, show_areas=show_areas, show_cities=show_cities)
    if show_areas and any(location.alternative_matches):
        st.caption("Кадры из альтернативных зон для сравнения с вашим снимком.")
        columns = st.columns(len(location.alternative_matches))
        for number, (column, match) in enumerate(zip(columns, location.alternative_matches, strict=True), 1):
            if match is None:
                continue
            with column:
                try:
                    st.image(gallery_image(match.path), caption=f"Зона {number}", width="stretch")
                except (OSError, ValueError):
                    st.caption(f"Зона {number}")
                st.link_button("Кадр в Mapillary ↗", match.url)
    osm = f"https://www.openstreetmap.org/?mlat={location.latitude}&mlon={location.longitude}"
    osm += f"#map=15/{location.latitude}/{location.longitude}"
    st.link_button("Открыть в OpenStreetMap ↗", osm)

    if gps is not None:
        with st.expander("Координаты из GPS-метаданных фото"):
            st.write(f"**Широта** {gps[0]:.6f}° · **Долгота** {gps[1]:.6f}°")
    st.divider()
    render_gallery(location, mode)


st.markdown(
    """
    <header class="geo-hero">
        <span class="geo-brand">GeoLocate AI</span>
        <h1>Найдите место по фотографии</h1>
        <p>Визуальный поиск по улицам Минска и Гродно или по городам мира.</p>
    </header>
    """,
    unsafe_allow_html=True,
)

inputs, output = st.columns([0.36, 0.64], gap="medium", vertical_alignment="top")
with inputs:
    with st.container(border=True, key="input_panel"):
        st.subheader("Область поиска")
        mode = st.radio("Область поиска", (LOCAL, GLOBAL), horizontal=True, label_visibility="collapsed")
        st.caption(
            "Поиск по уличным фотографиям двух городов." if mode == LOCAL
            else "Оценка страны и крупного города по фотографии."
        )
        city_hint = None
        read_signs = False
        read_landmarks = False
        if mode == LOCAL:
            city_hint = st.selectbox(
                "Город, если известен", (None, "Minsk", "Grodno"),
                format_func=lambda city: CITY_LABELS.get(city, "Определить автоматически"),
                key="city_hint",
            )
        else:
            read_signs = st.checkbox("Учитывать читаемые названия на фото", key="read_signs",
                                     help="Дополнительная локальная проверка надписей в Windows.")
            if (ROOT / "data" / "whc-sites-2025.xls").is_file():
                read_landmarks = st.checkbox("Искать объекты ЮНЕСКО", key="read_landmarks",
                                             help="Возможная достопримечательность появится отдельной меткой на карте.")
        st.divider()
        st.subheader("Исходное фото")
        uploaded = st.file_uploader(
            "Загрузите фото", type=("jpg", "jpeg", "png"), max_upload_size=20, label_visibility="collapsed"
        )
        if uploaded is not None:
            content = uploaded.getvalue()
            file_name = uploaded.name
        else:
            examples = {label: path for label, path in DEMOS[mode].items() if path.is_file()}
            example = st.selectbox("Открыть пример", examples, index=None, placeholder="Выберите фото", key=f"demo_{mode}")
            content = None
            file_name = example
            if example is not None:
                try:
                    content = examples[example].read_bytes()
                except OSError:
                    st.error("Не удалось открыть файл примера.")

        image, gps = None, None
        if content is not None:
            try:
                image, gps = read_photo(content)
            except Image.DecompressionBombError:
                st.error("Фотография слишком большая. Уменьшите её разрешение.")
            except OSError:
                st.error("Не удалось открыть фото. Проверьте, что файл JPEG или PNG исправен.")
            except ValueError as error:
                st.error(str(error))
            if image is not None:
                preview = image.copy()
                preview.thumbnail((720, 430))
                st.image(preview, caption=file_name, width="stretch")

        extra_images, extra_hashes = [], []
        bad_sequence = False
        if mode == LOCAL and image is not None:
            from models.belarus_sequence_search import released_settings

            configurations = released_settings()
            if configurations:
                multi = "3" in configurations
                extra_upload = st.file_uploader(
                    "Дополнительные ракурсы" if multi else "Дополнительный ракурс", type=("jpg", "jpeg", "png"),
                    accept_multiple_files=multi, max_upload_size=20, help=(
                        "Добавьте соседние снимки того же места. Координаты относятся к первому кадру." if multi else
                        "Добавьте ещё один снимок той же улицы. Координаты относятся к первому кадру."
                    ),
                )
                extra_files = extra_upload if multi else [extra_upload] if extra_upload is not None else []
                if extra_files and str(len(extra_files) + 1) not in configurations:
                    accepted_counts = " или ".join(str(int(count) - 1) for count in sorted(configurations))
                    st.error(f"Допустимое число дополнительных кадров — {accepted_counts}.")
                    bad_sequence = True
                elif extra_files:
                    seen = {hashlib.sha256(content).digest()}
                    for upload in extra_files:
                        payload = upload.getvalue()
                        digest = hashlib.sha256(payload).digest()
                        if digest in seen:
                            st.error("Выберите разные кадры для совместного поиска.")
                            bad_sequence = True
                            break
                        try:
                            extra_images.append(read_photo(payload)[0])
                        except (OSError, ValueError, Image.DecompressionBombError):
                            st.error(f"Не удалось открыть дополнительный кадр «{upload.name}».")
                            bad_sequence = True
                            break
                        seen.add(digest)
                        extra_hashes.append(digest)
        run = st.button("Определить местоположение", type="primary", width="stretch",
                        disabled=image is None or bad_sequence)

image_hash = hashlib.sha256(content).hexdigest() if image is not None else None
result_key = (mode, image_hash, city_hint, read_signs, read_landmarks, tuple(extra_hashes), bad_sequence)
if st.session_state.get("result_key") != result_key or run:
    st.session_state.pop("location", None)
    st.session_state["result_key"] = result_key

with output:
    with st.container(border=True, key="result_panel"):
        if run and image is not None:
            try:
                with st.spinner(f"{METHODS[mode]} анализирует фото…"):
                    st.session_state["location"] = analyze(image, mode, city_hint, read_signs=read_signs,
                                                           read_landmarks=read_landmarks, extra_images=extra_images)
            except Exception:
                LOGGER.exception("Ошибка геолокации в режиме %s", mode)
                st.error("Не удалось обработать фото. Подробности записаны в журнал приложения.")
        location = st.session_state.get("location")
        if location is None:
            st.markdown(
                '<section class="geo-empty"><h2>Результат поиска</h2>'
                '<p>Здесь появятся предполагаемые координаты, карта и доступные похожие кадры.</p></section>',
                unsafe_allow_html=True,
            )
        else:
            render_result(location, mode, gps, key=f"map_{mode}_{image_hash}_{city_hint}", read_landmarks=read_landmarks)
