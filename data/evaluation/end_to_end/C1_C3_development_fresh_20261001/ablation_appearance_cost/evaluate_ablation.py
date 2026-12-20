"""Reuse the exact baseline diagnostic; redirect only run input/output folder."""
from pathlib import Path
import json
import runpy
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
namespace = runpy.run_path(str(BASE / 'identity_diagnostic.py'))
main = namespace['main']
main.__globals__['OUT'] = HERE
main()

baseline = pd.read_csv(BASE / 'identity/summary.csv').set_index('system')
new = pd.read_csv(HERE / 'identity/summary.csv').set_index('system')
pd.testing.assert_series_equal(baseline.loc['local'], new.loc['local'])
old_observations = pd.read_csv(BASE / 'global/global_observations.csv', dtype={'frame_name': str}).sort_values('source_row').reset_index(drop=True)
new_observations = pd.read_csv(HERE / 'global/global_observations.csv', dtype={'frame_name': str}).sort_values('source_row').reset_index(drop=True)
pd.testing.assert_frame_equal(old_observations.drop(columns='global_id'), new_observations.drop(columns='global_id'))
rows = []
for method, metrics in [('Local IDs without cross-camera merging', baseline.loc['local']), ('Appearance-only cost + 2 m geometry gate', new.loc['global']), ('Appearance + geometry cost', baseline.loc['global'])]:
    rows.append({'Method': method, 'IDP': metrics.id_precision, 'IDR': metrics.id_recall, 'IDF1': metrics.idf1})
table = pd.DataFrame(rows)
table.to_csv(HERE / 'comparison.csv', index=False)
metadata = {'method': 'appearance-only cost + 2 m geometry gate', 'split': 'development', 'alpha': 1.0, 'cost': '1 - cosine_similarity', 'geometry_gate_m': 2.0, 'gate_rule': 'distance > 2.0 rejected (unchanged)', 'acceptance_cost': 0.5, 'min_votes': 2, 'min_support_ratio': .30, 'max_same_camera_overlap': 0, 'cached_observations_identical_except_global_id': True, 'baseline_local_metrics_identical': True, 'identity_evaluator': 'exact baseline identity_diagnostic.py reused', 'production_changes': False}
(HERE / 'ablation_protocol.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
print(table.to_string(index=False))
