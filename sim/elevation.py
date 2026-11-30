"""Ground height from the open AWS Terrain Tiles (Mapzen "terrarium" PNG, zoom 13, mostly SRTM 30 m on land).

Tiles are downloaded once into RL_Bus/data/dem/ (not committed). Height in metres = R x 256 + G + B / 256 - 32768,
bilinear between pixels; sea and bridges over water read as 0.
"""
import io
import math
from pathlib import Path

import requests
try:
    import truststore
    truststore.inject_into_ssl()      # use the OS certificate store (corporate / Windows setups)
except ImportError:
    pass

Z = 13
URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
UA = {"User-Agent": "transit-demand-study/0.1 (personal research script)"}
DIR = Path(__file__).resolve().parent.parent / "data" / "dem"


def _tile_xy(lat, lon, z=Z):
    """fractional slippy-map tile coordinates of a point at zoom z"""
    n = 2 ** z
    return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n


class DEM:
    """elevation from terrain tiles (terrarium format), downloaded once into data/dem/"""
    def __init__(self):
        """an empty tile cache"""
        self.tiles = {}
        DIR.mkdir(parents=True, exist_ok=True)

    def _tile(self, tx, ty):
        """the RGB array of tile (tx, ty), downloaded and cached on first use"""
        k = (tx, ty)
        if k not in self.tiles:
            from PIL import Image
            p = DIR / f"{tx}_{ty}.png"
            if not p.exists():
                r = requests.get(URL.format(z=Z, x=tx, y=ty), headers=UA, timeout=60); r.raise_for_status()
                p.write_bytes(r.content)
            self.tiles[k] = Image.open(io.BytesIO(p.read_bytes())).convert("RGB").load()
        return self.tiles[k]

    def height(self, lat, lon):
        """elevation (m) at a point, bilinear between tile pixels"""
        x, y = _tile_xy(lat, lon)
        px, py = (x % 1) * 256 - 0.5, (y % 1) * 256 - 0.5
        tx, ty = int(x), int(y)

        def h(ix, iy):
            """elevation at pixel (ix, iy) relative to the point's tile"""
            r, g, b = self._tile(tx + ix // 256, ty + iy // 256)[ix % 256, iy % 256]
            return r * 256 + g + b / 256 - 32768

        x0, y0 = math.floor(px), math.floor(py); fx, fy = px - x0, py - y0
        v = (h(x0, y0) * (1 - fx) * (1 - fy) + h(x0 + 1, y0) * fx * (1 - fy) + h(x0, y0 + 1) * (1 - fx) * fy + h(x0 + 1, y0 + 1) * fx * fy)
        return max(v, 0.0)
