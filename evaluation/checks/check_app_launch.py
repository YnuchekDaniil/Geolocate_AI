"""Exercise an offline inference through the real Streamlit page."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import torch
from streamlit.testing.v1 import AppTest
from threadpoolctl import threadpool_limits

from utils import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("local", "global"))
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--unesco", action="store_true", help="Check the Sydney Opera House example")
    args = parser.parse_args()
    if args.unesco and args.mode != "global":
        parser.error("--unesco requires global mode")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    mode, demo, city, nation = {
        "local": ("Минск и Гродно", "Минск", "Minsk", "Belarus"),
        "global": ("Весь мир", "Фото из папки examples", "Berlin", "Germany"),
    }[args.mode]
    if args.unesco:
        demo, city, nation = "Сиднейский оперный театр", "Sydney", "Australia"
    with threadpool_limits(4):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240).run()
        app.radio[0].set_value(mode).run()
        if args.unesco:
            app.checkbox(key="read_landmarks").check().run()
        app.selectbox(key=f"demo_{mode}").set_value(demo).run()
        app.button[0].click().run()
    if app.exception or app.error:
        raise RuntimeError([v.value for v in (*app.exception, *app.error)])
    result = app.session_state["location"]
    if (result.city, result.country) != (city, nation):
        raise AssertionError(f"Unexpected result: {result.city}, {result.country}")
    maps = app.get("component_instance")
    if not any("streamlit_folium" in element.proto.component_name for element in maps):
        raise AssertionError("Interactive map did not render")
    if args.mode == "local" and (not result.matches or "SALAD" not in result.method):
        raise AssertionError("The complete local pipeline and photo matches are required")
    if args.unesco and (result.unesco is None or result.unesco.site_id != 166):
        raise AssertionError(f"Expected the Sydney Opera House: {result.unesco}")
    details = dict(mode=args.mode, environment=sys.prefix, app=str(ROOT / "app.py"), city=result.city,
                   country=result.country, latitude=result.latitude, longitude=result.longitude,
                   method=result.method, interactive_map=True, similar_photos=len(result.matches))
    if args.unesco:
        details["unesco"] = dict(site_id=result.unesco.site_id, name=result.unesco.name,
                                 latitude=result.unesco.latitude, longitude=result.unesco.longitude)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(details, ensure_ascii=False))


if __name__ == "__main__":
    main()
