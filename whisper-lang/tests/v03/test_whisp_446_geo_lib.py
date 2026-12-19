import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.geo_lib import bounding_box, geojson_point, haversine_km


def test_geo_lib():
    d = haversine_km(0.0, 0.0, 0.0, 1.0)
    assert 110.0 < d < 112.0
    assert bounding_box([(1.0, 2.0), (-3.0, 4.0)]) == (-3.0, 2.0, 1.0, 4.0)
    feat = geojson_point(30.2672, -97.7431, {"city": "Austin"})
    assert feat["geometry"]["coordinates"] == [-97.7431, 30.2672]


if __name__ == "__main__":
    test_geo_lib()
    print("WHISP-446_PASS")
