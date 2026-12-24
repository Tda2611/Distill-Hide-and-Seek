"""Package real-label bootstrap results and provenance without modifying runs."""
import hashlib
import json
import platform
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ['bootstrap_smoke_tcga', 'bootstrap_smoke_credit', 'bootstrap_tcga',
        'bootstrap_tcga_lam03_pilot', 'bootstrap_tcga_v2_smoke',
        'tcga_v2_val_lam01', 'tcga_v2_val_lam03', 'tcga_v2_val_lam06',
        'tcga_v2_test_fixed', 'tcga_v2_test_distill', 'credit_val_fixed',
        'credit_test_fixed', 'credit_test_bootstrap_only', 'credit_test_seed_only']
LOGS = ['bootstrap_tcga.log', 'bootstrap_tcga_lam03_pilot.log',
        'tcga_v2_val_lam01.log', 'tcga_v2_val_lam03.log', 'tcga_v2_val_lam06.log',
        'tcga_v2_test_fixed.log', 'tcga_v2_test_distill.log', 'credit_val_fixed.log',
        'credit_test_fixed.log', 'credit_test_bootstrap_only.log', 'credit_test_seed_only.log']


def main():
    output = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / 'experiments' / 'hs_real_labels_bootstrap_results.zip'
    files, missing = [], []
    for name in RUNS:
        folder = ROOT / 'experiments' / name
        if folder.is_dir():
            files.extend((p, Path('results_raw') / name / p.relative_to(folder)) for p in folder.rglob('*') if p.is_file())
        else:
            missing.append('experiments/' + name)
    for name in LOGS:
        p = ROOT / name
        if p.is_file():
            files.append((p, Path('logs') / name))
        else:
            missing.append(name)
    for name in ['utils/bootstrap_real_labels.py', 'hide_and_seek/model.py', 'hide_and_seek/perturbation_methods.py']:
        p = ROOT / name
        if p.is_file():
            files.append((p, Path('code') / name))
        else:
            missing.append(name)
    if not any(str(dest).startswith('results_raw') for _, dest in files):
        raise SystemExit('No run directories found; run this script from the project copy containing the results.')
    try:
        freeze = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True, stderr=subprocess.STDOUT)
    except Exception:
        freeze = 'pip freeze unavailable; installed package versions were not captured.\n'
    manifest = {'python': sys.version, 'platform': platform.platform(), 'missing_optional_paths': missing,
                'files': {str(dest).replace('\\', '/'): hashlib.sha256(src.read_bytes()).hexdigest() for src, dest in files}}
    readme = '''# Real-label bootstrap results

Raw run folders are in results_raw/, logs in logs/, and the current source snapshot in code/.
Each run contains config.json, metrics.csv, summary.json, feature frequencies and per-row masks when completed.
The manifest lists SHA-256 hashes and missing paths. Missing logs may correspond to commands run without tee.
Smoke and pilot runs are not final results. TCGA uses patient-level splits; Credit uses row-level splits.
The older TCGA bootstrap_tcga runs use an earlier two-way split and are exploratory.
TCGA v2 test may overlap with the previously inspected test set; it is not fully unseen.
Current code is a snapshot at packaging time, not proof of the exact version used by every historical run.
Config files and masks contain no feature values, but row indices can link to the original datasets.
Raw datasets are not included; obtain the source data separately for reproduction.
Results on real labels have no feature-selection ground truth. Stability is not correctness or causality.
The bootstrap-only and seed-only runs use different training samples and are not an exact variance decomposition.
'''
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        prefix = 'hs_real_labels_bootstrap_results/'
        z.writestr(prefix + 'README.md', readme)
        z.writestr(prefix + 'manifest.json', json.dumps(manifest, indent=2))
        z.writestr(prefix + 'environment.txt', freeze)
        for src, dest in files:
            z.write(src, prefix + str(dest).replace('\\', '/'))
    print('Created:', output)
    print('Files:', len(files), 'Missing optional paths:', len(missing))
    for item in missing:
        print('Missing:', item)


if __name__ == '__main__':
    main()
