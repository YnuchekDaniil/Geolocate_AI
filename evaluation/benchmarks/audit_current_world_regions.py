"""Reproduce the region metric for the current global predictions."""
import json

from evaluation.benchmark_geographic_city_ranking import OUTPUT as CITY_REPORT
from evaluation.benchmark_global_course import region_key
from evaluation.benchmark_streetclip_country_ranking import OUTPUT as COUNTRY_REPORT
from evaluation.compare_global_search import city_key
from models.streetclip_country_ranking import RELEASE
from utils import ROOT, load_city_catalog

OUTPUT = ROOT / "output/current_world_regions"


def catalog_regions():
    return {(place.country, city_key(place.city)): place.region
            for cities in load_city_catalog().values() for place in cities.values() if place.region}


def evaluate(rows, regions):
    results = []
    for row in rows:
        city, country = row["expected"]
        expected = regions.get((country, city_key(city)))
        if not expected:
            results.append(dict(image_id=row["image_id"], expected=row["expected"], scorable=False))
            continue
        result = dict(image_id=row["image_id"], expected=row["expected"], expected_region=expected, scorable=True)
        for phase in ("old", "new"):
            city, nation = row[phase]
            region = regions.get((nation, city_key(city)), "")
            result[phase] = dict(place=row[phase], region=region,
                                 correct=nation == country and region_key(region) == region_key(expected))
        results.append(result)
    scored = [row for row in results if row["scorable"]]
    return dict(photos=len(rows), scored=len(scored), before=sum(r["old"]["correct"] for r in scored),
                after=sum(r["new"]["correct"] for r in scored), predictions=results)


def main():
    base = json.loads((CITY_REPORT / "test.json").read_text(encoding="utf-8"))
    country_test = COUNTRY_REPORT / "test_guarded.json"
    if RELEASE.is_file() and country_test.is_file():
        validation = json.loads(country_test.read_text(encoding="utf-8"))
        if validation["passes_comparison"]:
            for name, split in (("world", "world"), ("earlier", "earlier_world")):
                updated = {row["image_id"]: row for row in validation["predictions"][split]}
                for row in base[f"{name}_predictions"]:
                    update = updated[row["image_id"]]
                    if update["old"] != row["new"]:
                        raise ValueError(f"{row['image_id']}: country comparison baseline mismatch")
                    row["new"] = update["new"]
    regions = catalog_regions()
    result = {name: evaluate(base[f"{name}_predictions"], regions) for name in ("world", "earlier")}
    OUTPUT.mkdir(exist_ok=True)
    report = dict(reference="WorldCities admin_name of the verified city", datasets=result)
    (OUTPUT / "test.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: {k: v for k, v in data.items() if k != "predictions"}
                      for key, data in result.items()}, indent=2))


if __name__ == "__main__":
    main()
