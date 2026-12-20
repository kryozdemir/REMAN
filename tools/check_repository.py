"""Verify the frozen archive and regenerate the statistical tables."""
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main():
    with zipfile.ZipFile(ROOT/'artifacts/frozen_source.zip') as z:
        def verify(rel, expected):
            assert hashlib.sha256(z.read(rel)).hexdigest() == expected, rel
        for version, fields in [('E10.5', 'runner_sha256'), ('E11.1', 'runner_hashes'), ('E11.2', 'runner_hashes')]:
            plan = json.loads((ROOT/f'manifests/{version}_plan.json').read_text())
            entries = plan[fields]
            if version == 'E10.5':
                entries = {'runner/'+rel: expected for rel, expected in entries.items()}
            else:
                entries = {'runners/'+method+'/'+rel: expected
                           for method, files in entries.items() for rel, expected in files.items()}
            for rel, expected in entries.items():
                verify(f'source_snapshots/kinematic/{version}/{rel}', expected)
            print(version, "runner hashes PASS")
        config = json.loads((ROOT/'manifests/E14c_frozen_config.json').read_text())
        for rel, expected in config['code_sha256'].items():
            if rel != 'README.md':
                verify('source_snapshots/flight/'+rel, expected)
        assert hashlib.sha256((ROOT/'manifests/E14c_scenarios.json').read_bytes()).hexdigest()==config['scenario_sha256']
        print("Flight code and scenario hashes PASS (9 code files; historical README excluded)")
        for info in z.infolist():
            if info.filename.endswith('.py'):
                compile(z.read(info), info.filename, 'exec')
    for p in (ROOT/'source_snapshots').rglob('*.py'):
        compile(p.read_bytes(), str(p), 'exec')
    print("Frozen and cleaned Python source syntax PASS")
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        subprocess.run([sys.executable, str(ROOT/'analysis/analyze.py'),'--source',str(ROOT/'analysis/input_M01'),'--out',str(dest)],check=True,stdout=subprocess.DEVNULL)
        for f in sorted((ROOT/'analysis/reproduced_M02').glob('*.csv')):
            pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(dest/f.name),check_exact=False,rtol=1e-10,atol=1e-12)
            print(f.name,"PASS")
    print("Repository statistics/source verification PASS (no simulation or training)")

if __name__ == '__main__':
    main()
