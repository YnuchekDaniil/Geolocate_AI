import os
import pandas as pd
import torch
import streamlit as st
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
from transformers import CLIPProcessor, CLIPModel
from geopy.distance import geodesic

# 1. СЛОВАРИ СЕМАНТИЧЕСКОГО АНАЛИЗА
SEMANTIC_FEATURES = {
    "Image Context": [
        "A clear street view photograph taken outdoors",
        "A geographic landscape or nature scenery",
        "An indoor room interior or home furniture",
        "A digital computer logo, icon or graphic emblem",
        "A close-up studio shot of a product or object",
        "A macro photo of an animal or pet",
        "A text document, screenshot or abstract pattern"
    ],

    "Architecture": [
        "Modern Urban Buildings", "General Residential Area", "Soviet Modernism and Brutalism",
        "Stalinist Empire Architecture", "Post-Soviet Panel Housing (Khrushchyovka)",
        "European Historical Center", "European Gothic Cathedrals", "European Urban Center",
        "Baroque and Rococo Buildings", "Classical Roman/Greek Style", "Modern Glass Skyscrapers",
        "Traditional Japanese Pagodas", "Chinese Imperial Architecture", "Mediterranean White Stucco Houses",
        "American Suburban Residential (Stick-built)", "Industrial/Factory Area", "Wooden Nordic Architecture",
        "Middle Eastern Clay/Adobe Houses", "Latin American Favelas/Slums", "British Terraced Housing",
        "Alpine Chalets", "Colonial Spanish Architecture", "South Asian Temple Architecture"
    ],
    "Writing & Signs": [
        "Latin alphabet signage", "Cyrillic alphabet signs", "Japanese Kanji and Kana",
        "Chinese Hanzi characters", "Korean Hangul script", "Arabic calligraphy signs",
        "Thai or South Asian scripts", "Greek letters", "Hebrew writing", "Vietnamese (Latin with diacritics)",
        "Bengali script", "Hindi Devanagari", "No visible text or blurry signs",
        "Yellow Pedestrian Sign Borders (CIS specific)", "Stop sign in local language",
        "Street name signs on house corners", "Free-standing metal street signs"
    ],
    "Infrastructure": [
        "Standard Paved Street", "Right-hand traffic system", "Left-hand traffic system",
        "Yellow road markings (USA/Canada/South Africa)", "White road markings (Europe/CIS)",
        "Overhead trolleybus or tram wires", "Cobblestone streets", "Asian-style messy overhead power lines",
        "Modern bicycle infrastructure", "Dirt roads and unpaved paths", "Painted tree trunks (common in CIS/Mexico)",
        "Concrete block pavement (Tiles style)", "Chevron road signs (Red-White)", "Chevron road signs (Black-Yellow)"
    ],
    "Nature & Climate": [
        "Urban Area (No Nature)", "Public City Park", "Coniferous forest (Pines, Spruces)",
        "Deciduous forest (Oaks, Birches)", "Tropical palm trees", "Mediterranean cypress and olives",
        "Arid desert and sand", "Snowy winter landscape", "Mountainous alpine terrain",
        "Flat steppe or grasslands", "Coastal sea and ocean views", "Rice terraces and paddies",
        "Red soil/dirt (Common in Brazil/Africa)", "Lush jungle vegetation", "Savanna landscape"
    ],
    "OSINT & Markers": [
        "Concrete A-shaped utility poles (CIS/Soviet)",
        "Concrete poles with holes (Hungary/Poland/Romania)",
        "Wooden utility poles with ladder rungs",
        "Lattice steel electrical towers",
        "Utility poles with painted lower half (White/Black)",
        "European-style plastic road bollards (White with black/red stripe)",
        "Scandinavian-style snow poles (Reflective markers)",
        "Yellow license plates (Rear - UK/Netherlands/Luxembourg)",
        "Blue European license plate strips",
        "Yellow license plates (Front and Rear - NY/Colombia/Israel)",
        "Square-shaped license plates",
        "Double-headed traffic lights (Common in Japan)",
        "Back of road signs painted grey",
        "Back of road signs painted black (Brazil/Mexico)",
        "Specific fire hydrant shapes (US style vs European)",
        "Post-box styles (UK Red Pillar vs US Blue Box)"
    ]
}


@st.cache_resource
def load_model(checkpoint_path="geolocal/StreetCLIP"):
    model = CLIPModel.from_pretrained(checkpoint_path)
    processor = CLIPProcessor.from_pretrained(checkpoint_path)
    return model, processor


@st.cache_data
def load_unesco_data():
    file_path = "data/whc-sites-2025.xls"
    if not os.path.exists(file_path):
        return pd.DataFrame()
    return pd.read_excel(file_path)


@st.cache_data
def load_cities_and_coords(min_population: int = 100000):
    csv_path = "data/worldcities.csv"
    if not os.path.exists(csv_path):
        return None, None, None
    df = pd.read_csv(csv_path)
    df = df[df['population'] >= min_population].copy()
    df = df.dropna(subset=['city', 'country', 'lat', 'lng', 'admin_name'])
    cities_by_country = {}
    city_to_coord = {}
    city_to_region = {}
    for country, group in df.groupby('country'):
        sorted_group = group.sort_values('population', ascending=False)
        city_list = sorted_group['city'].astype(str).unique().tolist()[:150]
        cities_by_country[country] = city_list
        for _, row in sorted_group.iterrows():
            city_to_coord[(country, row['city'])] = (row['lat'], row['lng'])
            city_to_region[(country, row['city'])] = row['admin_name']
    return cities_by_country, city_to_coord, city_to_region


def get_exif_coords(image):
    try:
        exif = image._getexif()
        if not exif: return None
        gps_info = {}
        for tag, value in exif.items():
            if TAGS.get(tag) == 'GPSInfo':
                for t in value:
                    sub_tag = GPSTAGS.get(t, t)
                    gps_info[sub_tag] = value[t]
        if gps_info:
            def to_deg(v):
                return float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600

            lat = to_deg(gps_info['GPSLatitude'])
            lon = to_deg(gps_info['GPSLongitude'])
            if gps_info['GPSLatitudeRef'] != 'N': lat = -lat
            if gps_info['GPSLongitudeRef'] != 'E': lon = -lon
            return lat, lon
    except:
        return None
    return None


def predict_location(image: Image.Image, model, processor, cities_by_country, city_to_coord, city_to_region, unesco_df):
    exif_coords = get_exif_coords(image)

    # --- ПОДГОТОВКА ---
    img_inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        image_features = model.get_image_features(**img_inputs)
        if hasattr(image_features, 'pooler_output'):
            image_features = image_features.pooler_output
        image_features /= image_features.norm(dim=-1, keepdim=True)

    logit_scale = model.logit_scale.exp()

    def get_similarities(text_list):
        text_inputs = processor(text=text_list, return_tensors="pt", padding=True)
        with torch.no_grad():
            text_features = model.get_text_features(**text_inputs)
            if hasattr(text_features, 'pooler_output'):
                text_features = text_features.pooler_output
            text_features /= text_features.norm(dim=-1, keepdim=True)
            logits = (image_features @ text_features.T) * logit_scale
            return logits.softmax(dim=-1)[0]

    # --- 1. СЕМАНТИЧЕСКИЙ АНАЛИЗ ---
    semantics = {}
    for cat, features in SEMANTIC_FEATURES.items():
        s_probs = get_similarities(features)
        idx = torch.argmax(s_probs).item()
        semantics[cat] = {"label": features[idx], "conf": s_probs[idx].item()}

    # --- ФИЛЬТР : ПРОВЕРКА ТИПА КОНТЕНТА ---
    context = semantics["Image Context"]
    is_valid_geo = "photograph" in context["label"] or "landscape" in context["label"]
    if not is_valid_geo or context["conf"] < 0.40:
        return {
            "source": "Invalid Context",
            "semantics": semantics,
            "error": f"Тип контента: '{context['label']}', уверенность: '{context["conf"]:.1%}'. Геолокация отклонена (не географическое фото)."
        }

    # --- 2. СТРАНА ---
    countries = list(cities_by_country.keys())
    country_probs_tensor = get_similarities(countries)

    for category, data in semantics.items():
        if category == "Image Context": continue
        if data["conf"] > 0.5:
            top_k_indices = torch.topk(country_probs_tensor, 10).indices
            check_prompts = [f"A photo of {data['label']} in {countries[idx]}" for idx in top_k_indices]
            match_probs = get_similarities(check_prompts)
            for i, country_idx in enumerate(top_k_indices):
                boost = 1.0 + (match_probs[i].item() * 0.5)
                country_probs_tensor[country_idx] *= boost

    country_probs_tensor /= country_probs_tensor.sum()
    top_c_idx = torch.argmax(country_probs_tensor).item()
    top_country = countries[top_c_idx]
    country_confidence = country_probs_tensor[top_c_idx].item()

    # --- 3. ГОРОД ---
    city_list = cities_by_country.get(top_country, ["Unknown"])
    probs_city = get_similarities(city_list)
    top_city = city_list[torch.argmax(probs_city).item()]
    city_conf = torch.max(probs_city).item()
    region = city_to_region.get((top_country, top_city), "Unknown Region")

    # --- 4. ЮНЕСКО ---
    landmark_found = None
    landmark_conf = 0.0
    if not unesco_df.empty:
        country_unesco = unesco_df[unesco_df['states_name_en'].str.contains(top_country, na=False)]
        if not country_unesco.empty:
            landmarks = country_unesco['site_name_en'].tolist()
            l_probs = get_similarities(landmarks + ["generic street", "unidentified building"])
            l_idx = torch.argmax(l_probs).item()
            if l_idx < len(landmarks) and l_probs[l_idx] > 0.75:
                landmark_found = country_unesco.iloc[l_idx]
                landmark_conf = l_probs[l_idx].item()

    # --- 5. КООРДИНАТЫ ---
    city_lat_lon = city_to_coord.get((top_country, top_city), (0.0, 0.0))
    lat, lon = city_lat_lon
    source = "AI Prediction"

    if exif_coords:
        lat, lon = exif_coords
        source = "EXIF Metadata"
    elif landmark_found is not None:
        l_lat, l_lon = landmark_found['latitude'], landmark_found['longitude']
        if geodesic(city_lat_lon, (l_lat, l_lon)).km < 100:
            lat, lon = l_lat, l_lon
            source = "UNESCO Landmark"

    return {
        "country": top_country, "country_conf": country_confidence,
        "region": region, "city": top_city, "city_conf": city_conf,
        "top_cities": sorted(zip(city_list, probs_city.tolist()), key=lambda x: x[1], reverse=True)[:3],
        "country_probs": {countries[i]: country_probs_tensor[i].item() for i in range(len(countries))},
        "landmark": landmark_found['site_name_en'] if landmark_found is not None else None,
        "landmark_conf": landmark_conf,
        "lat": lat, "lon": lon, "source": source, "semantics": semantics
    }