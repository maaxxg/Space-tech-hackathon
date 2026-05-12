"""Fix the task005-summary cell to avoid Python <3.12 f-string nesting issue."""
import json

NB_PATH = 'D:/Space-tech-hackathon/notebooks/02_rasters.ipynb'

with open(NB_PATH, 'r', encoding='utf-8') as f:
    nb = json.load(f)

new_source = [
    "# Task 005: Completion summary\n",
    "print('=== Task 005 -- Real Static Priors Complete ===')\n",
    "print(f'Frame: CRS={T5_CRS}, shape=({T5_H},{T5_W}), cell={T5_CELL}m')\n",
    "print(f'Output: static_priors.npy shape={static_priors.shape} dtype={static_priors.dtype}')\n",
    "print(f'SHA-256: {sha_static}')\n",
    "print()\n",
    "print('{:<30} {:>8} {:>8} {:>10}'.format('channel', 'min', 'max', 'std'))\n",
    "for i, name in enumerate(CHANNEL_NAMES):\n",
    "    ch = static_priors[i]\n",
    "    print('{:<30} {:>8.4f} {:>8.4f} {:>10.4f}'.format(name, ch.min(), ch.max(), ch.std()))\n",
    "print()\n",
    "print(f'road_density normalisation divisor (max raw count): {road_max_count}')\n",
    "print(f'distance_to_road max before normalisation: {road_max_dist_m:.1f} m')\n",
    "print(f'elevation abs range: {elev_abs_min:.2f} - {elev_abs_max:.2f} m')\n",
    "print(f'slope max: {slope_max_deg:.2f} degrees')\n",
    "print()\n",
    "print('New deps: osmium (pyosmium) 4.3.1, geopandas 1.1.3, shapely 2.1.2, fiona 1.10.1')\n",
    "print()\n",
    "print('meta.json additions (for Task 009):')\n",
    "_meta5 = {\n",
    "    'static_priors_channels': CHANNEL_NAMES,\n",
    "    'static_priors': {\n",
    "        'road_density': {\n",
    "            'source': 'OSM',\n",
    "            'road_tags': sorted(ROAD_TAGS),\n",
    "            'normalisation_divisor': road_max_count,\n",
    "        },\n",
    "        'distance_to_road': {\n",
    "            'source': 'OSM (derived)',\n",
    "            'max_distance_m': round(road_max_dist_m, 2),\n",
    "        },\n",
    "        'elevation': {\n",
    "            'source': 'Copernicus GLO-30',\n",
    "            'resampling': 'average 30m->100m',\n",
    "            'abs_min_m': round(elev_abs_min, 4),\n",
    "            'abs_max_m': round(elev_abs_max, 4),\n",
    "        },\n",
    "        'slope': {\n",
    "            'source': 'Copernicus GLO-30 (derived)',\n",
    "            'max_degrees': round(slope_max_deg, 4),\n",
    "        },\n",
    "        'water_mask': {\n",
    "            'source': 'OSM',\n",
    "            'filter': 'natural=water polygons + waterway=river|canal buffered 10m',\n",
    "            'snapshot_only': True,\n",
    "        },\n",
    "        'building_height_2018': {\n",
    "            'source': 'GHS-BUILT-H R2023A',\n",
    "            'variant': 'AGBH',\n",
    "            'rationale': 'AGBH includes only built cell fractions, comparable across cells',\n",
    "        },\n",
    "        'population_density_2020': {\n",
    "            'source': 'GHS-POP R2023A E2020',\n",
    "            'normalisation': 'log1p then min-max (heavy tail compression)',\n",
    "        },\n",
    "    },\n",
    "}\n",
    "print(json.dumps(_meta5, indent=2))\n",
]

for c in nb['cells']:
    if c.get('id') == 'task005-summary':
        c['source'] = new_source
        print('Fixed task005-summary cell.')
        break

with open(NB_PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print('Notebook written.')
