"""Display saved geometry results separately from resume compatibility."""
import csv
import json
import math
from pathlib import Path

from pipeline_tools.external_methods import output_base
from pipeline_tools.geometry_config import geometry_result_current

METHODS = ('3DGS', 'SuGaR', '2DGS', 'RaDe-GS')


def finite_metrics(row, keys):
    try:
        return all(math.isfinite(float(row[key])) for key in keys)
    except (KeyError, TypeError, ValueError):
        return False


def stored_geometry_results(root):
    """Index historical results shown in the metrics table, including old imports."""
    path = Path(root) / 'outputs/logs/evaluation_reports/summary_comparison.csv'
    results = set()
    if path.is_file():
        with path.open(encoding='utf-8', newline='') as stream:
            for row in csv.DictReader(stream):
                if row.get('Status') not in (None, '', 'COMPLETED'):
                    continue
                if finite_metrics(row, ('Chamfer Dist (cm)', 'Precision @2cm (%)', 'Recall @2cm (%)', 'F1 @2cm (%)')):
                    results.add((row.get('Kelas'), row.get('Model ID'), row.get('Metode')))
    return results


def geometry_status(root, cls, mdl, scale, options, experiment, stored):
    result = {}
    for method in METHODS:
        label = method + ('_scaffold_anchor' if experiment == 'scaffold_anchor' else '')
        available = (cls, mdl, label) in stored
        path = output_base(root, experiment) / method.replace('-', '').lower() / cls / mdl / 'geometry/metrics.json'
        try:
            report = json.loads(path.read_text(encoding='utf-8'))
            available |= finite_metrics(report, ('chamfer_distance_cm', 'precision_at_2cm_pct', 'recall_at_2cm_pct', 'f1_at_2cm_pct'))
        except (OSError, ValueError):
            pass
        current = geometry_result_current(root, cls, mdl, method, scale, options, experiment)
        result[method] = {'available': bool(available or current), 'current': current}
    return result
