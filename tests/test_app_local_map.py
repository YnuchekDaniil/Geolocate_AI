import json
import unittest

from streamlit.testing.v1 import AppTest

from utils import ROOT, Location


class LocalMapTests(unittest.TestCase):
    def map_script(self, app):
        folium = next(item for item in app.get("component_instance") if "streamlit_folium" in item.proto.component_name)
        return json.loads(folium.proto.json_args)["script"]

    def test_plausible_areas_are_visible_by_default_and_can_be_hidden(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        app.session_state["location"] = Location("Minsk", "Belarus", 53.91, 27.57,
                                                  alternative_areas=((53.94, 27.59),))
        app.run()
        toggle = next(item for item in app.toggle if item.label == "Показать альтернативные зоны")
        self.assertTrue(toggle.value)
        self.assertIn("L.circle(", self.map_script(app))
        toggle.set_value(False).run()
        toggled = next(item for item in app.toggle if item.label == toggle.label)
        self.assertFalse(toggled.value)
        self.assertNotIn("L.circle(", self.map_script(app))
        self.assertFalse(app.exception)
