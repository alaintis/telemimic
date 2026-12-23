"""Render training losses and fixed-panel simulator evaluation as PNG and SVG."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def rows(path):
    if not path.exists(): return []
    with path.open() as f: return list(csv.DictReader(f))


def series(data, x, y):
    result = []
    for r in data:
        try:
            a, b = float(r[x]), float(r[y])
            if np.isfinite(a) and np.isfinite(b): result.append((a, b))
        except (ValueError, TypeError, KeyError): pass
    return np.array(result).T if result else np.empty((2, 0))


def plot(run):
    train, evaluation, coverage = rows(run/'train_log.csv'), rows(run/'evaluation_history.csv'), rows(run/'coverage_history.csv')
    robot = json.loads((run/'args.json').read_text()).get('robot', '') if (run/'args.json').exists() else ''
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.spines.top':False,
                         'axes.spines.right':False, 'axes.grid':True, 'grid.alpha':.18})
    fig, ax = plt.subplots(2, 3, figsize=(15, 8), layout='constrained')
    for axis, key, label, color in [(ax[0,0],'wm_loss','World-model prediction loss','#2563eb'),
                                  (ax[0,1],'pi_loss','Policy objective loss','#7c3aed'),
                                  (ax[0,2],'v_loss','Critic loss','#0891b2')]:
        x, y = series(train, 'wall_h', key)
        axis.plot(x, y, color=color, lw=1, alpha=.85)
        axis.set_title(label, loc='left', fontweight='bold')
        if key != 'pi_loss' and len(y) and np.all(y > 0): axis.set_yscale('log')
    x, y = series(evaluation, 'train_wall_h', 'norm_return')
    ax[1,0].plot(x, y, 'o-', color='#2563eb', ms=4)
    ax[1,0].set_title('Fixed-panel full-motion return', loc='left', fontweight='bold')
    ax[1,0].set_ylabel('Normalized return')
    x, failed = series(evaluation, 'train_wall_h', 'n_failed')
    _, total = series(evaluation, 'train_wall_h', 'n_motions')
    if len(x) and len(failed) == len(total):
        ax[1,1].plot(x, total-failed, 'o-', color='#16a34a', label='Completed', ms=4)
        ax[1,1].plot(x, failed, 'o-', color='#dc2626', label='Failed', ms=4)
        ax[1,1].set_ylim(-1, max(total)+1); ax[1,1].legend(frameon=False)
    ax[1,1].set_title('Fixed evaluation panel: motion counts', loc='left', fontweight='bold')
    x, y = series(coverage, 'train_wall_h', 'seen_fraction')
    ax[1,2].plot(x, y*100, color='#d97706', lw=2)
    ax[1,2].set_ylim(0, 101); ax[1,2].set_ylabel('Training clips visited (%)')
    ax[1,2].set_title('Cumulative simulation coverage', loc='left', fontweight='bold')
    if not coverage:
        ax[1,2].text(.5,.5,'Waiting for coverage records',ha='center',transform=ax[1,2].transAxes,color='#64748b')
    for axis in ax.flat: axis.set_xlabel('Accumulated training time (hours)')
    if not evaluation:
        for axis in ax[1,:2]: axis.text(.5,.5,'Waiting for first evaluation',ha='center',transform=axis.transAxes,color='#64748b')
    fig.suptitle(f'{robot.upper()} · SMPL-conditioned InstantTrack', fontsize=18, fontweight='bold')
    fig.supxlabel('Completed = no tracking termination over the full clip. Policy loss is an imagined-rollout objective, not an accuracy score.', fontsize=9)
    for suffix in ('png','svg'):
        temp = run/f'metrics.tmp.{suffix}'
        fig.savefig(temp, dpi=160, facecolor='white'); temp.replace(run/f'metrics.{suffix}')
    plt.close(fig)


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run',type=Path,required=True)
    plot(p.parse_args().run)
