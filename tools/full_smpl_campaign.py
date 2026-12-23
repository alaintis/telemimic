"""Run all training shards repeatedly, retaining model/optimizer state and auditing coverage.

The 128-motion validation panel is fixed and excluded from training. Sharding
bounds GPU reference memory while keeping InstantTrack's GPU-resident inner loop.
"""
import argparse
import csv
import hashlib
import heapq
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from smpl_convergence import record_phase


def write_json(path, value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def make_shards(manifest, root, max_frames):
    rows=[r for r in manifest['paired'] if r['split']=='train']
    rows.sort(key=lambda r:hashlib.sha256(r['clip'].encode()).hexdigest())
    # Balance duration so a small final shard is not oversampled for a full phase.
    n=max(1,(sum(r['frames50'] for r in rows)+max_frames-1)//max_frames)
    shards=[[] for _ in range(n)];heap=[(0,i) for i in range(n)];heapq.heapify(heap)
    for r in sorted(rows,key=lambda r:r['frames50'],reverse=True):
        if r['frames50'] > max_frames: raise ValueError(f"One clip exceeds reference memory bound: {r['clip']}")
        frames,i=heapq.heappop(heap)
        if frames+r['frames50']>max_frames:
            heapq.heappush(heap,(frames,i));i=len(shards);shards.append([]);frames=0
        shards[i].append(r['clip']);heapq.heappush(heap,(frames+r['frames50'],i))
    assert set(sum(shards,[]))==set(manifest['splits']['train'])
    assert not set(sum(shards,[])) & set(manifest['splits']['eval128'])
    for i,names in enumerate(shards):
        folder=root/'shards'/manifest['robot']/f'{i:03d}';folder.mkdir(parents=True,exist_ok=True)
        wanted = set(names)
        for old in folder.glob("*.npz"):
            if old.stem not in wanted:
                raise ValueError(f"Unexpected motion in shard {folder}: {old.name}. Use a clean data directory.")
        for name in names:
            p=folder/(name+'.npz')
            if not p.exists():p.symlink_to((root/manifest['robot']/(name+'.npz')).resolve())
    return shards


def checkpoint(run):
    path=run/'last.pt'
    return torch.load(path,map_location='cpu',weights_only=False) if path.exists() else None


def main():
    p=argparse.ArgumentParser()
    p.set_defaults(robot='g1')
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--hours', type=float, required=True, help='Wall-time budget for this invocation, including evaluation')
    p.add_argument('--max_frames',type=int,default=8000000)
    p.add_argument('--phase_minutes',type=float,default=15)
    p.add_argument('--plateau_cycles',type=int,default=0,help='0 disables cycle-level stopping')
    p.add_argument('--plateau_delta',type=float,default=.005)
    args=p.parse_args();run=args.run;run.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    args.deadline = time.time() + args.hours * 3600
    if args.hours <= 0.05 or args.phase_minutes <= 0 or args.max_frames <= 0:
        p.error("Allow more than three minutes and select positive phase and shard sizes")
    config = json.loads((Path(__file__).resolve().parents[1]/"configs/g1_smpl.json").read_text())
    flags = []
    for name, value in config.items():
        if value is True:
            flags.append("--" + name)
        elif value is not None and value is not False:
            flags.extend(["--" + name, str(value)])
    manifest=json.loads((args.data/(args.robot+'_manifest.json')).read_text())
    previous = run/'data_manifest.json'
    if previous.exists() and json.loads(previous.read_text()) != manifest:
        raise ValueError("The dataset changed since this run began. Choose a new run directory.")
    write_json(previous, manifest)
    shards=make_shards(manifest,args.data,args.max_frames)
    previous_shards = run/'shards.json'
    if previous_shards.exists() and json.loads(previous_shards.read_text()) != shards:
        raise ValueError("The shard size changed since this run began. Choose a new run directory.")
    write_json(previous_shards, shards)
    status_path=run/'campaign.json'
    status=json.loads(status_path.read_text()) if status_path.exists() else {'next_phase':0,'robot':args.robot}
    seen=set(json.loads((run/'coverage.json').read_text())['seen']) if (run/'coverage.json').exists() else set()
    training=set(manifest['splits']['train'])
    status.update(deadline=args.deadline,train_clips=len(training),eval_clips=128,n_shards=len(shards),state='running')
    status.pop('error',None)
    write_json(status_path,status)
    (run/'TRAINING_DONE').unlink(missing_ok=True)
    (run/'CAMPAIGN_EXITED').unlink(missing_ok=True)
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    evaluation=(run/'evaluation_watch.log').open('a')
    evaluator=subprocess.Popen([sys.executable,'-u','tools/watch_smpl_eval.py','--run',str(run),'--robot',args.robot,
        '--motion_dir',str(args.data/'splits'/args.robot/'eval128'),'--smpl_dir',str(args.data/'human')],
        env=env,stdout=evaluation,stderr=subprocess.STDOUT)
    child=None
    def mark_coverage(ck):
        if ck is None:return
        c=ck.get('data_coverage')
        if c:seen.update(n for n,visited in zip(c['motion_names'],c['seen'].tolist()) if visited)
        write_json(run/'coverage.json',{'seen':sorted(seen),'total':len(training),'seen_fraction':len(seen & training)/len(training)})
        path=run/'coverage_history.csv';fresh=not path.exists()
        with path.open('a') as f:
            w=csv.writer(f)
            if fresh:w.writerow(['iteration','train_wall_h','seen_fraction','seen_clips','total_clips'])
            w.writerow([ck['iteration'],ck['wall_time']/3600,len(seen & training)/len(training),len(seen & training),len(training)])
    try:
        while time.time() < args.deadline-180:
            phase=status['next_phase'];shard=phase%len(shards)
            ck=checkpoint(run);mark_coverage(ck)
            previous_wall=ck['wall_time'] if ck else 0
            previous_iteration=ck['iteration'] if ck else -1
            if previous_iteration>=2000000:
                status['state']='iteration_limit';break
            duration=min(args.phase_minutes*60,args.deadline-time.time()-180)
            cmd=[sys.executable,'-u','-m','instanttrack.train',*flags,'--motion_dir',str(args.data/'shards'/args.robot/f'{shard:03d}'),
                 '--smpl_dir',str(args.data/'human'),'--log_dir',str(run),'--seed',str(phase),
                 '--max_hours',str((previous_wall+duration)/3600)]
            if ck:cmd+=['--resume',str(run/'last.pt'),'--resume_new_motion']
            del ck
            status.update(phase=phase,shard=shard,cycle=phase//len(shards),phase_started=time.time())
            write_json(status_path,status)
            print('PHASE',phase,'shard',shard,'clips',len(shards[shard]),'seconds',duration,flush=True)
            with (run/'stdout.log').open('a') as log:
                child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
                last_coverage=0
                while child.poll() is None:
                    if evaluator.poll() is not None:raise RuntimeError('Evaluation worker exited; inspect evaluation_watch.log')
                    if time.time()>args.deadline-120:
                        child.terminate();child.wait(timeout=60);break
                    if time.time()-last_coverage>60:
                        mark_coverage(checkpoint(run));last_coverage=time.time()
                        # Full last.pt is durable; old auxiliary snapshots need not fill the disk.
                        for old in sorted(run.glob('ckpt_*.pt'))[:-2]:old.unlink(missing_ok=True)
                    time.sleep(10)
                if child.returncode and time.time()<args.deadline-180:
                    # A new process recreates the CUDA context. Resume only from
                    # an atomic checkpoint, and bound retries across the campaign.
                    # Numerical aborts and configuration errors are not retried.
                    if child.returncode in (-11,-6,139,134) and (run/'last.pt').exists() and status.get('crash_retries',0)<2:
                        status['crash_retries']=status.get('crash_retries',0)+1
                        status['last_crash']={'phase':phase,'exit':child.returncode,'at':time.time()}
                        write_json(status_path,status)
                        print('RETRY from full checkpoint',status['last_crash'],flush=True)
                        continue
                    raise RuntimeError(f'Training phase {phase} failed: exit {child.returncode}')
            ck=checkpoint(run);mark_coverage(ck)
            convergence=None
            # A deadline/interruption can leave a partially trained group.
            # Keep it pending for resume and do not call that a full cycle.
            phase_completed=(child.returncode==0 and
                             ck['wall_time']-previous_wall >= args.phase_minutes*60-.5)
            if args.plateau_cycles and phase_completed:
                convergence=record_phase(run,phase,len(shards),previous_iteration,ck['iteration'],
                                         args.plateau_delta,args.plateau_cycles)
            del ck
            status['next_phase']=phase+1 if phase_completed else phase
            write_json(status_path,status)
            if convergence:
                status.update(state='validation_plateau',convergence=convergence)
                break
        status['state']='finished_budget' if status['state']=='running' else status['state']
    except BaseException as e:
        status.update(state='failed',error=str(e));raise
    finally:
        if child is not None and child.poll() is None:child.terminate();child.wait(timeout=60)
        write_json(status_path,status)
        (run/'TRAINING_DONE').write_text(status['state'])
        try:evaluator.wait(timeout=max(1,min(90,args.deadline-time.time()-20)))
        except subprocess.TimeoutExpired:evaluator.terminate();evaluator.wait(timeout=30)
        print('CAMPAIGN',status['state'],flush=True)
        (run/'CAMPAIGN_EXITED').write_text(status['state'])


if __name__=='__main__':main()
