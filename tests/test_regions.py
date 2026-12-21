import json
import tempfile
import unittest
from pathlib import Path

from regions import load_regions, parse_number, validate_regions


class RegionTests(unittest.TestCase):
    def test_parse_number(self):
        self.assertEqual(parse_number("0,62"), 0.62)
        self.assertEqual(parse_number("12 %"), 12.0)
        self.assertIsNone(parse_number("н/д"))

    def test_load_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "regions.csv"
            path.write_text(
                "region_id,name,trust_index,education_index\n"
                "msk,Москва,0,62,0.78\n".replace("0,62", "\"0,62\""),
                encoding="utf-8",
            )
            regions = load_regions(path)
            self.assertEqual(len(regions), 1)
            self.assertEqual(regions[0].id, "msk")
            self.assertEqual(regions[0].get("trust_index"), 0.62)
            self.assertIn("trust_index=0.62", regions[0].profile(["trust_index"]))

    def test_load_json_and_validate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "regions.json"
            path.write_text(
                json.dumps({"regions": [{"id": "spb", "name": "Санкт-Петербург", "x": 0.4}]}),
                encoding="utf-8",
            )
            regions = load_regions(path)
            self.assertEqual(regions[0].name, "Санкт-Петербург")
            self.assertEqual(validate_regions(regions, ["x"]), [])
            self.assertIn("spb", validate_regions(regions, ["x", "y"])[0])


if __name__ == "__main__":
    unittest.main()
