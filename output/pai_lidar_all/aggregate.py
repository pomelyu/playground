"""Run from project root. Summarize three PAI LiDAR experiments in centimetres."""
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT.resolve().parents[1]))
from experiment_pai_lidar_calibration import RMSE_COLUMNS as METRICS, RMSE_PAIRS, add_initial_errors, write_lidar_reports

LABELS = ['sphere_10m_cm','sphere_30m_cm','sphere_60m_cm','range_uniform_3_65m_cm']
KEYS = ['prior','frames','algorithm']
ALGORITHMS = ['icp','hand-eye','entropy','hand-eye-entropy-joint','icp-entropy-joint']


def read_scores(clip):
    directory = ROOT/clip.name
    if directory.joinpath('results.json').exists():
        scores = pd.read_csv(directory/'errors.csv')
        sources = [json.loads((directory/'results.json').read_text())]
    elif not (ROOT.parent/'pai_lidar_joint/comparison.csv').exists():
        with ZipFile(ROOT.parent/'previous_experiments.zip') as archive:
            with archive.open('pai_lidar_joint/comparison.csv') as source:
                scores = pd.read_csv(source)
            sources = [json.loads(archive.read(f'{name}/results.json'))
                       for name in ('pai_lidar_joint','pai_lidar_entropy','pai_lidar_comparison')]
    else:
        scores = pd.read_csv(ROOT.parent/'pai_lidar_joint/comparison.csv')
        sources = [json.loads((ROOT.parent/name/'results.json').read_text())
                   for name in ('pai_lidar_joint','pai_lidar_entropy','pai_lidar_comparison')]
    assert all(source['clip']==clip.name and source['seed']==42 and source['trans_std']==.1
               and source['rot_std']==1 for source in sources)
    truth = np.array(sources[0]['truth'])
    assert all(np.allclose(source['truth'],truth) for source in sources)
    assert len(scores)==66 and not scores.duplicated(KEYS).any()
    assert np.isfinite(scores[METRICS].values).all()
    for row in scores.itertuples():
        if row.algorithm == 'baseline':
            continue
        models = {}
        for source in sources:
            models.update(source['experiments'][row.prior]['results'][str(row.frames)])
        record = models[row.algorithm]
        assert len(set(record['spin_indices'])) == row.frames
        assert record['status'] == row.status
        pose = np.array(record['lidar_to_vehicle'])
        np.testing.assert_allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3),atol=1e-8)
        difference = pose-truth
        for radius,column in zip([10,30,60],METRICS):
            expected = np.sqrt(np.sum(difference[:3,3]**2)+radius**2*np.sum(difference[:3,:3]**2)/3)
            np.testing.assert_allclose(expected,getattr(row,column),atol=1e-9)
    if 'clip' in scores:
        assert scores.pop('clip').eq(clip.name).all()
    scores.insert(0,'clip',clip.name)
    return add_initial_errors(scores.drop(columns=scores.filter(regex="^before_").columns))


def main():
    scores = pd.concat([read_scores(clip) for clip in sorted(Path('data/pai').iterdir()) if clip.is_dir()],ignore_index=True)
    write_lidar_reports(scores, ROOT/'all_errors.csv')
    compact = scores[['clip', *KEYS,'status']].copy()
    paired_labels = [label for metric in LABELS for label in (f"before_{metric}", metric)]
    compact[paired_labels] = scores[RMSE_PAIRS].values * 100
    compact.to_csv(ROOT/'per_clip_cm.csv',index=False)
    groups = compact.groupby(KEYS)
    assert groups.clip.nunique().eq(3).all()
    summary = groups[paired_labels].agg(lambda column: np.sqrt(np.mean(column**2)))
    summary['fitted_clips'] = groups.status.agg(lambda status: (status=='fitted').sum())
    summary['clip_count'] = groups.size()
    summary.to_csv(ROOT/'aggregate_cm.csv')
    print(scores.status.value_counts())
    print(summary.xs(199,level='frames').round(3).to_string())
    print(compact[(compact.frames==199)&(compact.prior=='identity')].pivot(index='clip',columns='algorithm',values=LABELS[-1]).round(3).to_string())


if __name__=='__main__':
    main()
