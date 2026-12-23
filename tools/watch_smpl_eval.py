"""Evaluate immutable snapshots on the same held-out panel throughout a campaign."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from plot_smpl_training import plot


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--motion_dir',required=True)
    p.add_argument('--smpl_dir',required=True)
    p.add_argument('--robot',required=True)
    p.add_argument('--interval',type=float,default=300)
    p.add_argument('--once',action='store_true')
    args=p.parse_args(); run=args.run
    out=run/'evaluations'; out.mkdir(parents=True,exist_ok=True)
    history=run/'evaluation_history.csv'
    done=None; last_eval=0; last_plot=0
    while True:
        now=time.time(); final=(run/'TRAINING_DONE').exists()
        last=run/'last.pt'
        if last.exists():
            st=last.stat(); current=(st.st_ino,st.st_mtime_ns,st.st_size)
            if current != done and (now-last_eval >= args.interval or final or args.once):
                snapshot=run/'.eval_snapshot.pt'
                snapshot.unlink(missing_ok=True); os.link(last,snapshot)
                stat=snapshot.stat(); frozen=(stat.st_ino,stat.st_mtime_ns,stat.st_size)
                temp=out/'pending.json'; temp.unlink(missing_ok=True)
                with (out/'evaluator.log').open('a') as log:
                    result=subprocess.run([sys.executable,'-u','-m','instanttrack.evaluate',
                        '--robot',args.robot,'--run_dir',str(run),'--ckpt',str(snapshot),
                        '--motion_dir',args.motion_dir,'--smpl_dir',args.smpl_dir,'--output_json',str(temp)],
                        stdout=log,stderr=subprocess.STDOUT)
                if result.returncode:
                    snapshot.unlink(missing_ok=True)
                    print('EVALUATION_FAILED',result.returncode,flush=True)
                    if args.once or final: raise RuntimeError('Evaluation failed; see evaluations/evaluator.log')
                    last_eval=time.time()
                else:
                    r=json.loads(temp.read_text()); temp.replace(out/f"iteration_{r['iteration']:09d}.json")
                    best_path=run/'best_eval.json'
                    best=json.loads(best_path.read_text()) if best_path.exists() else None
                    if best is None or (r['norm_return'], -r['n_failed']) > (best['norm_return'], -best['n_failed']):
                        candidate=run/'.best.pt.tmp';candidate.unlink(missing_ok=True)
                        os.link(snapshot,candidate);candidate.replace(run/'best.pt')
                        candidate=run/'best_eval.json.tmp';candidate.write_text(json.dumps(r,indent=2));candidate.replace(best_path)
                    snapshot.unlink(missing_ok=True)
                    latest=run/'latest_eval.json.tmp'; latest.write_text(json.dumps(r,indent=2));latest.replace(run/'latest_eval.json')
                    row={k:r[k] for k in ('iteration','train_wall_h','evaluated_at','norm_return','n_motions','n_failed')}
                    row['n_success']=r['n_motions']-r['n_failed']; row['failed']=json.dumps(r['failed'])
                    fresh=not history.exists()
                    with history.open('a') as f:
                        w=csv.DictWriter(f,fieldnames=list(row))
                        if fresh:w.writeheader()
                        w.writerow(row)
                    print(json.dumps({k:v for k,v in row.items() if k!='failed'}),flush=True)
                    done=frozen;last_eval=time.time();plot(run)
            if final and done == current: return
        if args.once:
            if not last.exists(): raise FileNotFoundError(last)
            return
        if now-last_plot > 30:
            plot(run);last_plot=now
        time.sleep(10)


if __name__=='__main__':main()
