"""Verify determinism of Task 005 static_priors.npy generation."""
import os, json, hashlib, warnings, tempfile
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.windows import from_bounds as window_from_bounds
from rasterio.features import rasterize
from rasterio.enums import MergeAlg
from affine import Affine
import pyproj
import scipy.ndimage
import osmium
from osmium.geom import WKBFactory
import shapely.wkb
import shapely.geometry
warnings.filterwarnings('ignore')

ROOT = 'D:/Space-tech-hackathon'
FRAME_JSON = os.path.join(ROOT, 'data', 'processed', '_frame.json')

with open(FRAME_JSON) as f:
    fr = json.load(f)

T5_CRS = fr['crs']
T5_WEST, T5_SOUTH, T5_EAST, T5_NORTH = fr['bounds_meters']
T5_H, T5_W = fr['shape']
T5_CELL = fr['cell_size_m'][0]
T5_TRANSFORM = Affine(T5_CELL, 0.0, T5_WEST, 0.0, -T5_CELL, T5_NORTH)

OSM_PBF = os.path.join(ROOT, 'data', 'raw', 'osm', 'ile-de-france-260505.osm.pbf')
DEM_RAW = os.path.join(ROOT, 'data', 'raw', 'dem', 'paris_dem.tif')
BUILT_H_RAW = os.path.join(ROOT, 'data', 'raw', 'ghsl', 'GHS_BUILT_H_AGBH_E2018_GLOBE_R2023A_54009_100_V1_0.tif')
POP_RAW = os.path.join(ROOT, 'data', 'raw', 'ghsl', 'GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0.tif')

ROAD_TAGS = frozenset({
    'motorway', 'trunk', 'primary', 'secondary', 'tertiary',
    'residential', 'unclassified', 'motorway_link', 'trunk_link',
    'primary_link', 'secondary_link', 'tertiary_link', 'living_street',
})
WATER_BUFFER_M = 10.0

# Mollweide bounds for windowed read
_t_to_moll = pyproj.Transformer.from_crs('EPSG:2154', 'ESRI:54009', always_xy=True)
_corners = [(T5_WEST, T5_SOUTH), (T5_EAST, T5_SOUTH), (T5_EAST, T5_NORTH), (T5_WEST, T5_NORTH)]
_xs_m = [_t_to_moll.transform(x, y)[0] for x, y in _corners]
_ys_m = [_t_to_moll.transform(x, y)[1] for x, y in _corners]
MOLL_W5 = min(_xs_m); MOLL_E5 = max(_xs_m)
MOLL_S5 = min(_ys_m); MOLL_N5 = max(_ys_m)
MOLL_BUF5 = 10000

_to_wgs84 = pyproj.Transformer.from_crs('EPSG:2154', 'EPSG:4326', always_xy=True)
_to_epsg2154 = pyproj.Transformer.from_crs('EPSG:4326', 'EPSG:2154', always_xy=True)
_w_lon, _s_lat = _to_wgs84.transform(T5_WEST - 1000, T5_SOUTH - 1000)
_e_lon, _n_lat = _to_wgs84.transform(T5_EAST + 1000, T5_NORTH + 1000)


class RoadWayHandler(osmium.SimpleHandler):
    def __init__(self, to_2154, bbox, road_tags):
        super().__init__()
        self.to_2154 = to_2154
        self.bbox = bbox
        self.road_tags = road_tags
        self.wkb_fab = WKBFactory()
        self.roads = []
        self.errors = 0

    def way(self, w):
        tags = {t.k: t.v for t in w.tags}
        hw = tags.get('highway', '')
        if hw not in self.road_tags:
            return
        try:
            wkb = self.wkb_fab.create_linestring(w)
            g = shapely.wkb.loads(wkb, hex=True)
        except Exception:
            self.errors += 1
            return
        bx = g.bounds
        wl, sl, el, nl = self.bbox
        if bx[0] > el or bx[2] < wl or bx[1] > nl or bx[3] < sl:
            return
        lons = [c[0] for c in g.coords]
        lats = [c[1] for c in g.coords]
        xs, ys = self.to_2154.transform(lons, lats)
        if len(xs) < 2:
            return
        self.roads.append((int(w.id), hw, shapely.geometry.LineString(zip(xs, ys))))


print('Extracting roads...')
rh = RoadWayHandler(_to_epsg2154, (_w_lon, _s_lat, _e_lon, _n_lat), ROAD_TAGS)
rh.apply_file(OSM_PBF, locations=True)
rh.roads.sort(key=lambda x: x[0])
print(f'Roads: {len(rh.roads)}, errors: {rh.errors}')

road_shapes = []
for _, _, g in rh.roads:
    coords = list(g.coords)
    for i in range(len(coords) - 1):
        seg = shapely.geometry.LineString([coords[i], coords[i+1]])
        road_shapes.append((shapely.geometry.mapping(seg), 1))

road_count = rasterize(shapes=road_shapes, out_shape=(T5_H, T5_W), transform=T5_TRANSFORM,
                       fill=0, dtype='int32', merge_alg=MergeAlg.add)
road_max_count = int(road_count.max())
road_density = road_count.astype('float32') / road_max_count

road_binary = (road_count > 0).astype('uint8')
road_dist_px = scipy.ndimage.distance_transform_edt(1 - road_binary)
road_dist_m = road_dist_px * T5_CELL
road_max_dist_m = float(road_dist_m.max())
distance_to_road = (road_dist_m / road_max_dist_m).astype('float32')


class WaterWayHandler(osmium.SimpleHandler):
    def __init__(self, to_2154, bbox, buffer_m):
        super().__init__()
        self.to_2154 = to_2154
        self.bbox = bbox
        self.buffer_m = buffer_m
        self.wkb_fab = WKBFactory()
        self.water_geoms = []
        self.errors = 0

    def way(self, w):
        tags = {t.k: t.v for t in w.tags}
        if tags.get('natural') == 'water':
            wtype = 'water_polygon'
        elif tags.get('waterway') in ('river', 'canal'):
            wtype = 'waterway_line'
        else:
            return
        try:
            wkb = self.wkb_fab.create_linestring(w)
            g = shapely.wkb.loads(wkb, hex=True)
        except Exception:
            self.errors += 1
            return
        bx = g.bounds
        wl, sl, el, nl = self.bbox
        if bx[0] > el or bx[2] < wl or bx[1] > nl or bx[3] < sl:
            return
        lons = [c[0] for c in g.coords]
        lats = [c[1] for c in g.coords]
        xs, ys = self.to_2154.transform(lons, lats)
        if len(xs) < 2:
            return
        self.water_geoms.append((int(w.id), wtype, shapely.geometry.LineString(zip(xs, ys))))


print('Extracting water...')
wh = WaterWayHandler(_to_epsg2154, (_w_lon, _s_lat, _e_lon, _n_lat), WATER_BUFFER_M)
wh.apply_file(OSM_PBF, locations=True)
wh.water_geoms.sort(key=lambda x: x[0])

water_shapes = []
for osm_id, wt, geom in wh.water_geoms:
    if wt == 'water_polygon':
        coords = list(geom.coords)
        if len(coords) >= 4 and coords[0] == coords[-1]:
            poly = shapely.geometry.Polygon(coords)
            if poly.is_valid and poly.area > 0:
                water_shapes.append((shapely.geometry.mapping(poly), 1))
                continue
        buf = geom.buffer(WATER_BUFFER_M)
        if buf.is_valid and buf.area > 0:
            water_shapes.append((shapely.geometry.mapping(buf), 1))
    else:
        buf = geom.buffer(WATER_BUFFER_M)
        if buf.is_valid and buf.area > 0:
            water_shapes.append((shapely.geometry.mapping(buf), 1))

water_mask_raw = rasterize(shapes=water_shapes, out_shape=(T5_H, T5_W), transform=T5_TRANSFORM,
                           fill=0, dtype='uint8', all_touched=True)
water_mask = np.clip(water_mask_raw, 0, 1).astype('float32')
print(f'Water cells: {water_mask.sum():.0f}')

# DEM
print('Processing DEM...')
with rasterio.open(DEM_RAW) as src:
    src_crs = src.crs
    src_nodata = src.nodata
    dem_raw_data = src.read(1).astype('float32')
    src_transform_dem = src.transform

if src_nodata is not None:
    dem_raw_data[dem_raw_data == src_nodata] = np.nan

elev_data = np.zeros((T5_H, T5_W), dtype='float32')
reproject(
    source=dem_raw_data, destination=elev_data,
    src_transform=src_transform_dem, src_crs=str(src_crs),
    dst_transform=T5_TRANSFORM, dst_crs=T5_CRS,
    resampling=Resampling.average,
    src_nodata=np.nan if src_nodata is None else src_nodata,
    dst_nodata=np.nan,
)

n_nan_e = int(np.isnan(elev_data).sum())
if n_nan_e > 0:
    valid_mask = ~np.isnan(elev_data)
    ind = scipy.ndimage.distance_transform_edt(~valid_mask, return_distances=False, return_indices=True)
    elev_data[~valid_mask] = elev_data[tuple(ind[:, ~valid_mask])]

elev_abs_min = float(elev_data.min())
elev_abs_max = float(elev_data.max())
dy, dx = np.gradient(elev_data)
slope_deg = (np.arctan(np.sqrt((dx/T5_CELL)**2 + (dy/T5_CELL)**2)) * 180 / np.pi).astype('float32')
elevation = ((elev_data - elev_abs_min) / (elev_abs_max - elev_abs_min)).astype('float32')
slope = np.clip(slope_deg / 90.0, 0.0, 1.0).astype('float32')


def reproj_ghsl(src_path, nd_fallback):
    with rasterio.open(src_path) as src:
        nd = src.nodata if src.nodata is not None else nd_fallback
        win = window_from_bounds(
            MOLL_W5 - MOLL_BUF5, MOLL_S5 - MOLL_BUF5,
            MOLL_E5 + MOLL_BUF5, MOLL_N5 + MOLL_BUF5,
            src.transform
        )
        win = win.round_lengths().round_offsets()
        raw = src.read(1, window=win).astype('float32')
        wt = src.window_transform(win)
    raw[raw == nd] = 0.0
    raw[raw < 0] = 0.0
    dst = np.zeros((T5_H, T5_W), dtype='float32')
    reproject(source=raw, destination=dst, src_transform=wt, src_crs='ESRI:54009',
              dst_transform=T5_TRANSFORM, dst_crs=T5_CRS,
              resampling=Resampling.average, src_nodata=None, dst_nodata=0.0)
    return np.clip(dst, 0.0, None)


print('Reprojecting GHS-BUILT-H...')
bh_raw = reproj_ghsl(BUILT_H_RAW, -1.0)
bh_min = bh_raw.min(); bh_max = bh_raw.max()
building_height_2018 = ((bh_raw - bh_min) / (bh_max - bh_min)).astype('float32')

print('Reprojecting GHS-POP...')
pop_raw = reproj_ghsl(POP_RAW, -200.0)
pop_log1p = np.log1p(pop_raw)
population_density_2020 = ((pop_log1p - pop_log1p.min()) / (pop_log1p.max() - pop_log1p.min())).astype('float32')

# Stack
static_priors2 = np.stack([
    road_density, distance_to_road, elevation, slope,
    water_mask, building_height_2018, population_density_2020,
], axis=0).astype('float32')

# Save to temp and hash
with tempfile.NamedTemporaryFile(suffix='.npy', delete=False) as tmp:
    np.save(tmp.name, static_priors2)
    tmp_path = tmp.name

with open(tmp_path, 'rb') as f:
    sha2 = hashlib.sha256(f.read()).hexdigest()
os.unlink(tmp_path)

original_sha = 'bac1247ae76df448e2b6c9890ded01211ffe64d902d25ad1b5c9bb7e189bc289'
print()
print(f'Original SHA:   {original_sha}')
print(f'Recomputed SHA: {sha2}')
print(f'Determinism: {"PASS -- byte-identical" if sha2 == original_sha else "FAIL -- not identical"}')
print(f'Arrays equal: {np.array_equal(static_priors2, np.load(os.path.join(ROOT, "data/processed/static_priors.npy")))}')
