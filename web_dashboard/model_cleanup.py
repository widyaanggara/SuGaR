"""Delete one catalogue slot while holding the queue's worker lock."""
import csv
import io
import json
import shutil
from pathlib import Path

from pipeline_tools.dataset_registry import CATALOG


def delete_model_data(queue, data):
    cls, mdl = data.get('class_name'), data.get('model_id')
    if not isinstance(cls, str) or not isinstance(mdl, str) or mdl not in CATALOG.get(cls, ()):
        raise ValueError('Pilih satu patung yang terdaftar.')
    if data.get('confirmation') != f'{cls}/{mdl}':
        raise ValueError('Ketik ID patung lengkap untuk mengonfirmasi penghapusan.')
    scope = data.get('scope', 'all')
    labels = {'sugar': 'SuGaR', '2dgs': '2DGS', 'radegs': 'RaDe-GS'}
    if scope not in ('all', 'results', *labels):
        raise ValueError('Pilihan penghapusan tidak dikenal.')
    whole = scope == 'all'
    results = scope == 'results'
    selected_labels = ('3DGS', *labels.values()) if results else (() if whole else (labels[scope],))
    report_labels = {name for label in selected_labels for name in (label, label + '_scaffold_anchor')}
    root = queue.root.resolve()

    # These top-level storage folders may intentionally point to another disk.
    # Only their roots are trusted; links further down remain forbidden.
    storage_roots = {root / name: (root / name).resolve()
                     for name in ('outputs', 'datasets')}

    def checked(path):
        path = Path(path).absolute()
        boundary = next((base for base in storage_roots if path.is_relative_to(base)), root)
        destination = storage_roots.get(boundary, root)
        resolved = path.resolve()
        if (not path.is_relative_to(boundary) or path == boundary
                or not resolved.is_relative_to(destination) or resolved == destination):
            raise ValueError('Lokasi data berada di luar folder penyimpanan; penghapusan dibatalkan.')
        # Stop at the configured storage root, allowing that link itself only.
        for item in (path, *path.parents):
            if item == boundary:
                break
            if item.is_symlink() or (hasattr(item, 'is_junction') and item.is_junction()):
                raise ValueError('Folder data berisi link/junction di dalam penyimpanan; penghapusan dibatalkan.')
        return path

    with queue.condition:
        if queue.active_id or any(j['status'] in ('RUNNING', 'STOPPING') for j in queue.jobs):
            raise ValueError('Hentikan pipeline dan tunggu proses selesai sebelum menghapus data.')
        paths = [root / 'datasets' / cls / mdl] if whole else []
        for base in ('outputs', 'outputs/ablations/scaffold_anchor'):
            methods = (('3dgs', 'sugar', '2dgs', 'radegs', 'scaffold', 'scaffold_gs', '3dgs_scaffold_anchor', 'sugar_scaffold_anchor')
                       if whole else ('3dgs', 'sugar', '2dgs', 'radegs', '3dgs_scaffold_anchor', 'sugar_scaffold_anchor')
                       if results else ((scope, 'sugar_scaffold_anchor') if scope == 'sugar' else (scope,)))
            for method in methods:
                paths.append(root / base / method / cls / mdl)
        log_patterns = ['*'] if whole else [label + '_*' for label in selected_labels]
        for pattern in log_patterns:
            paths.extend((root / 'outputs/logs/training_logs').glob(f'{cls}_{mdl}_{pattern}'))
        def affected_job(job):
            if (job['class_name'], job['model_id']) != (cls, mdl):
                return False
            if results:
                return job['action'] in ('3dgs', 'sugar', '2dgs', 'radegs', 'full_pipeline', 'evaluate', 'evaluate_visual')
            return (whole or job['action'] == scope
                    or (job['action'] in ('evaluate', 'evaluate_visual')
                        and (job.get('evaluation_method') == labels[scope]
                             or labels[scope] in job.get('evaluation_methods', [])))
                    or (scope == 'sugar' and job['action'] in ('evaluate', 'evaluate_visual')
                        and job.get('evaluation_method') == 'both')
                    or (job['status'] == 'QUEUED' and job['action'] == 'full_pipeline'))
        jobs = [j for j in queue.jobs if affected_job(j)]
        paths.extend(queue.folder / 'logs' / (j['id'] + '.log') for j in jobs)
        updates = {}
        for name in (('model_names', 'geometry_scales', 'geometry_settings') if whole else ()):
            path = checked(root / 'datasets' / (name + '.json'))
            if path.exists():
                values = json.loads(path.read_text(encoding='utf-8'))
                values.get(cls, {}).pop(mdl, None)
                if cls in values and not values[cls]:
                    del values[cls]
                updates[path] = json.dumps(values, ensure_ascii=False, indent=2) + '\n'
        report = checked(root / 'outputs/logs/evaluation_reports/summary_comparison.csv')
        markdown = checked(report.with_suffix('.md'))
        if report.exists():
            with report.open(encoding='utf-8', newline='') as stream:
                reader = csv.DictReader(stream)
                fields = reader.fieldnames
                if not fields or not {'Kelas', 'Model ID'}.issubset(fields):
                    raise ValueError('Kolom rekap evaluasi tidak dikenal; penghapusan dibatalkan.')
                if not whole and 'Metode' not in fields:
                    raise ValueError('Kolom metode rekap tidak ditemukan; penghapusan dibatalkan.')
                rows = [r for r in reader if not (
                    (r['Kelas'], r['Model ID']) == (cls, mdl)
                    and (whole or r['Metode'] in report_labels))]
            stream = io.StringIO(newline='')
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            updates[report] = stream.getvalue()
            updates[markdown] = '# Tabel Rekapitulasi Hasil Komparasi\n\n' + '\n'.join(
                ['| ' + ' | '.join(fields) + ' |', '| ' + ' | '.join(['---'] * len(fields)) + ' |'] +
                ['| ' + ' | '.join(str(r.get(f, '')).replace('|', '\\|') for f in fields) + ' |' for r in rows]) + '\n'
        elif markdown.exists():
            raise ValueError('Rekap CSV tidak ditemukan; periksa rekap Markdown sebelum menghapus.')
        for path in paths:
            checked(path)
            if path.is_dir():
                for child in path.rglob('*'):
                    checked(child)
        for path in updates:
            checked(path.with_suffix(path.suffix + '.tmp'))
        # Remove queued retries before deleting files so an I/O failure cannot restart them.
        queue.jobs = [j for j in queue.jobs if j not in jobs]
        queue._save()
        for j in jobs:
            queue.buffers.pop(j['id'], None)
        for path in paths:
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
        for path, content in updates.items():
            temporary = path.with_suffix(path.suffix + '.tmp')
            temporary.write_text(content, encoding='utf-8')
            temporary.replace(path)
        for folder in (('input', 'images', 'raw_video', 'ground_truth') if whole else ()):
            (root / 'datasets' / cls / mdl / folder).mkdir(parents=True, exist_ok=True)
        return {'message': (f'Semua data {cls}/{mdl} telah dihapus. Slot siap diisi kembali.' if whole
                            else f'Seluruh hasil 3DGS, SuGaR, 2DGS dan RaDe-GS {cls}/{mdl} telah dihapus. Dataset dan COLMAP tetap tersimpan.' if results
                            else f'Hasil {labels[scope]} {cls}/{mdl} telah dihapus. Dataset dan metode lain tetap tersimpan.')}
