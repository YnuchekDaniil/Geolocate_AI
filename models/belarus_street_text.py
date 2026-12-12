"""Use readable local street names to distinguish existing visual candidates."""
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

ROAD = frozenset(("улица", "ул", "вуліца", "вул", "проспект", "праспект", "просп",
                  "переулок", "пер", "завулак", "зав", "шоссе", "шаша", "площадь", "плошча",
                  "бульвар", "бульв", "проезд", "праезд", "набережная", "набярэжная"))
STOP = frozenset(("остановка", "прыпынак", "станция", "станцыя", "метро", "вокзал", "вакзал"))
ROUTE_NUMBER = re.compile(r"\b(?:маршрут|аўтобус|автобус|троллейбус|тралейбус|трамвай)\s*(?:№\s*)?([0-9]{1,3}[а-яa-z]?)\b")


def words(value):
    normalized = unicodedata.normalize("NFC", value.casefold()).replace("ё", "е")
    return tuple(re.findall(r"[^\W\d_]+|\d+", normalized))


@dataclass(frozen=True)
class Clue:
    name: tuple[str, ...]
    kind: str
    phrase: str
    explicit: bool


class StreetGazetteer:
    def __init__(self, elements):
        names = defaultdict(list)
        for item in elements:
            tags = item["tags"]
            values = [tags.get(key) for key in ("name", "name:ru", "name:be", "alt_name")]
            level = "street" if item["type"] == "way" else "stop"
            coords = item.get("geometry", [item])
            locations = np.array([(p["lat"], p["lon"]) for p in coords if "lat" in p])
            if not len(locations):
                continue
            starts = locations[:-1] if len(locations) > 1 else locations
            ends = locations[1:] if len(locations) > 1 else locations
            for name in set(filter(None, values)):
                for alias in name.split(";"):
                    key = tuple(word for word in words(alias) if word not in ROAD | STOP)
                    if key and sum(map(len, key)) >= 5:
                        names[level, key].append((starts, ends))
        self.names = {key: tuple(np.concatenate(cols) for cols in zip(*parts, strict=True))
                      for key, parts in names.items()}

    def clues(self, lines):
        found = {}
        for text in lines:
            tokens = words(text)
            if not tokens or len(tokens) > 12:
                continue
            for kind, context in (("street", ROAD), ("stop", STOP)):
                explicit = bool(context.intersection(tokens))
                content = tuple(word for word in tokens if word not in ROAD | STOP)
                if not content:
                    continue
                candidates = [content]
                if explicit:
                    away = tuple(word for word in content if not word.isdigit())
                    if away != content:
                        candidates.append(away)
                for name in candidates:
                    # A sign may consist of a street name plus the formal street type
                    # or just the full name on its own line.
                    if (kind, name) in self.names and (explicit or len(name) >= 2 or len(name[0]) >= 8):
                        clue = Clue(name, kind, text, explicit)
                        previous = found.get((kind, name))
                        if previous is None or explicit:
                            found[kind, name] = clue
        return tuple(found.values())

    def distances(self, clue, locations):
        starts, ends = self.names[clue.kind, clue.name]
        scale = np.array([111195., 111195. * np.cos(np.radians(locations[0, 0]))])
        a = (starts[None] - locations[:, None]) * scale
        vector = (ends - starts) * scale
        squared_length = np.einsum("nd,nd->n", vector, vector)
        fraction = -(a * vector).sum(axis=2) / np.maximum(squared_length, 1e-8)
        delta = a + np.clip(fraction, 0, 1)[:, :, None] * vector
        return np.linalg.norm(delta, axis=2).min(axis=1)


def select(cues, *, near, far, explicit_only):
    votes = set()
    for clue, meters in cues:
        if explicit_only and not clue.explicit:
            continue
        eligible = np.flatnonzero(meters <= near)
        if meters[0] >= far and len(eligible) == 1 and eligible[0] != 0:
            votes.add(int(eligible[0]))
    return next(iter(votes)) if len(votes) == 1 else 0
