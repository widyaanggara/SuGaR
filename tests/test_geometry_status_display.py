import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from web_dashboard.geometry_status import stored_geometry_results, geometry_status, METHODS
from web_dashboard.server import get_project_status


class GeometryStatusDisplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_csv_results_visible_without_current_receipts(self):
        path = self.root / 'outputs/logs/evaluation_reports/summary_comparison.csv'
        path.parent.mkdir(parents=True)
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['Kelas', 'Model ID', 'Metode', 'Status', 'Chamfer Dist (cm)', 'Precision @2cm (%)', 'Recall @2cm (%)', 'F1 @2cm (%)'])
            for method in METHODS:
                writer.writerow(['Dewa', 'model_01', method, 'COMPLETED', .7, 90, 80, 85])
            writer.writerow(['Dewa', 'model_02', '3DGS', 'COMPLETED', '-', '-', '-', '-'])
            writer.writerow(['Dewa', 'model_02', 'SuGaR', 'COMPLETED', 'nan', 1, 2, 3])
        status = get_project_status(self.root)['Dewa']['model_01']['geometry_results_by_experiment']
        self.assertTrue(all(state['available'] for state in status['baseline'].values()))
        self.assertFalse(any(state['current'] for state in status['baseline'].values()))
        self.assertFalse(any(state['available'] for state in status['scaffold_anchor'].values()))
        self.assertEqual(len(stored_geometry_results(self.root)), 4)

    def test_local_report_available_without_csv_or_calibration(self):
        path = self.root / 'outputs/ablations/scaffold_anchor/radegs/Dewa/model_01/geometry/metrics.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(chamfer_distance_cm=1, precision_at_2cm_pct=0,
            recall_at_2cm_pct=0, f1_at_2cm_pct=0)))
        status = geometry_status(self.root, 'Dewa', 'model_01', None, None, 'scaffold_anchor', set())
        self.assertEqual(status['RaDe-GS'], {'available': True, 'current': False})
        self.assertFalse(status['3DGS']['available'])

    def test_current_checks_still_control_completion(self):
        with patch('web_dashboard.geometry_status.geometry_result_current', return_value=True):
            status = geometry_status(self.root, 'Dewa', 'model_01', 1, None, 'baseline', set())
        self.assertEqual(len(status), 4)
        self.assertTrue(all(item == {'available': True, 'current': True} for item in status.values()))
