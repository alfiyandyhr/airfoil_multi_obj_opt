"""Build the static dashboard from the precomputed optimization results."""

import csv
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / 'dist'
METHOD_FOLDERS = {'LHS': 'lhs', 'DCGAN': 'dcgan', 'DCGAN+GF': 'mixed'}
MATCH_COLUMNS = ('CD', 'CL', *(f'X{i}' for i in range(1, 19)))


def asset_stem(row, rows_by_name):
    if row['Name'] == 'baseline':
        return Path('baseline/baseline')

    method, design = row['Name'].split()
    generation = design.split('S')[0]
    stem = Path(METHOD_FOLDERS[method]) / generation / design
    if method == 'DCGAN+GF' and generation == 'G1' and not (ROOT / 'database' / stem.with_suffix('.png')).is_file():
        # The mixed run starts with the same population as the DCGAN run.
        original = rows_by_name[f'DCGAN {design}']
        if any(float(original[key]) != float(row[key]) for key in MATCH_COLUMNS):
            raise ValueError(f'Shared DCGAN assets do not match {row["Name"]}')
        stem = Path('dcgan') / generation / design
    return stem


def build_results():
    with (ROOT / 'summary/summary_all.csv').open(newline='', encoding='utf-8') as source:
        rows = list(csv.DictReader(source))
    rows_by_name = {row['Name']: row for row in rows}
    if len(rows_by_name) != len(rows):
        raise ValueError('Duplicate airfoil names in the summary')
    if 'baseline' not in rows_by_name:
        raise ValueError('The summary is missing the baseline')

    methods = {method: [] for method in METHOD_FOLDERS}
    included = [row for row in rows if row['Method'] or row['Name'] == 'baseline']
    assets = set()
    for row in included:
        stem = asset_stem(row, rows_by_name)
        assets.add(stem)
        design = {
            'name': row['Name'],
            'asset': stem.as_posix(),
            'drag': float(row['CD']),
            'lift': float(row['CL']),
            'areaConstraint': float(row['A_constr']),
            'geometricFeasibility': 0.4 - float(row['GF_score']) if row['GF_score'].strip() else None,
            'constraintViolation': float(row['Constr_viol']),
            'feasible': row['Feasibility'] == 'Feasible',
            'pareto': row['Is_Pareto'] == 'Yes',
        }
        if row['Method']:
            methods[row['Method']].append(design)
        else:
            baseline = design

    for stem in sorted(assets):
        source = ROOT / 'database' / stem
        target = DIST / 'data' / stem
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source.with_suffix('.png'), target.with_suffix('.png'))
        shutil.copyfile(source.with_name(f'{source.name}_coords.dat'), target.with_suffix('.dat'))

    (DIST / 'data/results.json').write_text(
        json.dumps({'baseline': baseline, 'methods': methods}, separators=(',', ':'), allow_nan=False),
        encoding='utf-8',
    )
    print(f'Built {len(included) - 1:,} candidates and the baseline with {len(assets):,} CFD and profile pairs.')


def main():
    bundle = ROOT / 'node_modules/plotly.js-basic-dist-min'
    if not (bundle / 'plotly-basic.min.js').is_file():
        raise FileNotFoundError('Run npm ci before building the site.')

    shutil.copytree(ROOT / 'site', DIST, dirs_exist_ok=True)
    vendor = DIST / 'vendor'
    vendor.mkdir(exist_ok=True)
    for name in ('plotly-basic.min.js', 'LICENSE'):
        shutil.copyfile(bundle / name, vendor / name)
    build_results()


if __name__ == '__main__':
    main()
