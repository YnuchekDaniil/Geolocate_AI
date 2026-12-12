"""Use readable place names found by the optional local Windows OCR engine."""
import re
import unicodedata
from collections import defaultdict
from dataclasses import replace

from PIL import Image


ALIASES = {
    ("Belarus", "Minsk"): ("Минск", "Мінск"),
    ("Belarus", "Hrodna"): ("Гродно", "Гродна", "Grodno"),
    ("Poland", "Warsaw"): ("Warszawa", "Варшава"),
    ("Lithuania", "Vilnius"): ("Вильнюс",),
    ("Latvia", "Riga"): ("Рига",),
    ("Estonia", "Tallinn"): ("Таллин",),
    ("Germany", "Berlin"): ("Берлин",),
    ("France", "Paris"): ("Париж",),
    ("Czechia", "Prague"): ("Praha", "Прага"),
    ("Italy", "Rome"): ("Roma", "Рим"),
}
TRANSIT = frozenset(("bahnhof", "hauptbahnhof", "station", "central", "centrale", "gare",
                     "dworzec", "вокзал", "станция", "airport", "аэропорт", "aeroport",
                     "flughafen", "centraal", "centrala", "lennujaam", "lidosta"))


def words(text):
    plain = "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))
    return tuple(re.findall(r"[^\W\d_]+", plain))


class OCRPlaceLookup:
    def __init__(self, catalog):
        self.names = defaultdict(dict)
        for country, cities in catalog.items():
            for name, location in cities.items():
                for alias in (name, *ALIASES.get((country, name), ())):
                    tokens = words(alias)
                    if len("".join(tokens)) >= 4:
                        self.names[tokens][(name, country)] = location

    def evidence(self, lines):
        candidates = {}
        for line in lines:
            tokens = words(line)
            if not tokens or len(tokens) > 10:
                continue
            transit = bool(TRANSIT.intersection(tokens))
            for size in range(1, min(len(tokens), 4) + 1):
                for start in range(len(tokens) - size + 1):
                    phrase = tokens[start:start + size]
                    places = self.names.get(phrase)
                    if not places or (not transit and phrase != tokens):
                        continue
                    for key, place in places.items():
                        old = candidates.get(key)
                        item = (place, line, transit, len(places) == 1)
                        if old is None or item[2:] > old[2:]:
                            candidates[key] = item
        return tuple(candidates.values())

    def rank(self, lines, location):
        if location.method or location.geometrically_verified or location.regional_retrieval:
            return location
        candidates = self.evidence(lines)
        agreeing = [item for item in candidates if item[0].country == location.country and item[2] and item[3]]
        if len(agreeing) == 1:
            place, line, _, _ = agreeing[0]
            if place.city == location.city:
                return replace(location, text_evidence=line)
            suggestions = dict.fromkeys((f"{location.city}, {location.country}", *location.alternatives))
            suggestions.pop(f"{place.city}, {place.country}", None)
            alternatives = tuple(suggestions)[:2]
            return replace(place, alternatives=alternatives, text_evidence=line,
                           reference_alternatives=tuple(label for label in alternatives
                                                        if label in location.reference_alternatives))
        # A plain place name is a useful candidate but can also name a destination.
        unique = [item for item in candidates if item[3]]
        if len(unique) == 1:
            place, line, _, _ = unique[0]
            label = f"{place.city}, {place.country}"
            if (place.city, place.country) != (location.city, location.country):
                alternatives = tuple(dict.fromkeys((label, *location.alternatives)))
                alternatives = alternatives[:2]
                return replace(location, alternatives=alternatives, text_evidence=line,
                               reference_alternatives=tuple(option for option in alternatives
                                                            if option in location.reference_alternatives))
        return location


def read_lines(image, zoom=False):
    from winrt.windows.foundation import AsyncStatus
    from winrt.windows.globalization import Language
    from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage.streams import DataWriter

    photo = image.convert("L")
    photo.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    views = [photo]
    if zoom:
        width, height = photo.size
        # Inspect the street scene separately from the dashboard and corner overlays.
        for start in (0.05, 0.37):
            part = photo.crop((int(start * width), int(.14 * height), int((start + .58) * width), int(.69 * height)))
            if min(part.size) >= 48:
                ratio = min(2, 2048 / max(part.size))
                views.append(part.resize(tuple(int(ratio * value) for value in part.size), Image.Resampling.LANCZOS))
    engines = [OcrEngine.try_create_from_language(Language(language)) for language in ("en-US", "ru", "fr-FR")]
    lines = []
    for view in views:
        bitmap = SoftwareBitmap(BitmapPixelFormat.GRAY8, *view.size)
        writer = DataWriter()
        try:
            writer.write_bytes(view.tobytes())
            bitmap.copy_from_buffer(writer.detach_buffer())
            for engine in engines:
                if engine is None:
                    continue
                operation = engine.recognize_async(bitmap)
                status = operation.wait(3.0)
                if status == AsyncStatus.COMPLETED:
                    lines.extend(line.text.strip() for line in operation.get_results().lines if line.text.strip())
                elif status == AsyncStatus.STARTED:
                    operation.cancel()
        finally:
            bitmap.close()
            writer.close()
    return tuple(dict.fromkeys(lines))


def ocr_lines(image, zoom=False):
    try:
        return read_lines(image, zoom=zoom)
    except (ImportError, OSError, RuntimeError):
        return ()
