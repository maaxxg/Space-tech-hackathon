"""Strip outputs from notebook cells (manual nbstripout replacement)."""
import json

with open('notebooks/02_rasters.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        cell['outputs'] = []
        cell['execution_count'] = None
    # markdown/raw cells should not have outputs or execution_count
    elif cell['cell_type'] in ('markdown', 'raw'):
        cell.pop('outputs', None)
        cell.pop('execution_count', None)

with open('notebooks/02_rasters.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print('Outputs stripped.')
