"""Stream available BONES robot/human archives; retain compact clips, never archives.

Stages are resumable. Human extraction covers the entire NVIDIA human archive;
G1 covers the BONES G1 archive. Pairing
and exclusions are explicit, per robot. No pilot duration/count restriction.
"""
import argparse
import ast
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import time

import joblib
import numpy as np
import requests
from scipy.spatial.transform import Rotation

from prepare_smpl_data import RemoteParts, url, split_for, HUMAN_REV, BONES_REV


def categories(args):
    """Keep only clip/category fields from the full source metadata."""
    source=url('bones-studio/seed',BONES_REV,'metadata/seed_metadata_v004.csv',True)
    with requests.get(source,headers={'Authorization':'Bearer '+os.environ['HF_TOKEN']},stream=True,timeout=(30,120)) as response:
        response.raise_for_status()
        temp=args.out/'categories.csv.partial'
        with temp.open('w') as f:
            writer=csv.DictWriter(f,fieldnames=['clip','category']);writer.writeheader()
            # requests owns the response lifetime; wrapping urllib3.raw in a
            # TextIOWrapper can close it prematurely with recent urllib3.
            lines=(line.decode('utf-8')+'\n' for line in response.iter_lines())
            for row in csv.DictReader(lines):
                writer.writerow({'clip':Path(row['filename']).stem,'category':row['package']+'/'+row['category']})
        temp.replace(args.out/'categories.csv')


def atomic_npz(path, **arrays):
    temp = path.with_suffix('.partial')
    with temp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    temp.replace(path)


def convert(kind, name, data, destination, order):
    out = Path(destination)/(name+'.npz')
    try:
        if kind == 'human':
            d = joblib.load(io.BytesIO(data))
            poses = np.asarray(d['pose_aa']).reshape(-1, 24, 3)
            joints = np.asarray(d['smpl_joints'], dtype=np.float32)
            if joints.shape != (len(poses), 24, 3) or not np.any(joints):
                raise ValueError('invalid/placeholder human joints')
            if not np.isfinite(joints).all() or not np.isfinite(poses).all():
                raise ValueError('nonfinite human data')
            root = (Rotation.from_euler('x', 90, degrees=True) * Rotation.from_rotvec(poses[:, 0])
                    * Rotation.from_quat([.5, .5, .5, .5]).inv())
            local = np.einsum('tji,tkj->tki', root.as_matrix(), joints).astype('float32')
            quat = root.as_quat()[:, [3, 0, 1, 2]].astype('float32')
            fps = float(d['fps'])
            original_n, original_fps = len(d['original_pose_aa']), float(d['original_fps'])
            if not np.isfinite(fps) or fps <= 0 or not np.isfinite(original_fps) or original_fps <= 0:
                raise ValueError('invalid human frame rate')
            atomic_npz(out, joints_local=local, root_quat_wxyz=quat, fps=fps,
                       original_n=original_n, original_fps=original_fps, schema='sonic-human-local-v1')
            return {'clip': name, 'n': len(local), 'fps': fps, 'original_n': original_n,
                    'original_fps': original_fps}
        if kind == 'g1':
            stream = io.BytesIO(data)
            columns = stream.readline().decode().strip().split(',')
            raw = np.loadtxt(stream, delimiter=',', dtype=np.float64, ndmin=2)
            col = lambda names: raw[:, [columns.index(n) for n in names]]
            pos = col(['root_translate'+x for x in 'XYZ']) / 100
            quat = Rotation.from_euler('xyz', col(['root_rotate'+x for x in 'XYZ']), degrees=True).as_quat()[:, [3, 0, 1, 2]]
            joints = np.deg2rad(col([n if n in columns else n+'_dof' for n in order]))
            if not all(np.isfinite(v).all() for v in (pos, quat, joints)):
                raise ValueError('nonfinite G1 data')
            atomic_npz(out, root_pos=pos.astype('float32'), root_quat_wxyz=quat.astype('float32'),
                       joint_pos=joints.astype('float32'), joint_names=np.array(order), fps=120.)
            return {'clip': name, 'n': len(pos), 'fps': 120.}
        raise ValueError(f"Unknown motion source {kind}")
    except (ValueError, KeyError, EOFError) as e:
        return {'clip': name, 'error': str(e)}


def prepare(args):
    root = args.out
    destination = root/args.stage; destination.mkdir(parents=True, exist_ok=True)
    index_path = root/(args.stage+'_index.jsonl')
    prior = {r['clip']: r for r in map(json.loads, index_path.read_text().splitlines())} if index_path.exists() else {}
    done = {n for n, r in prior.items() if 'error' not in r and (destination/(n+'.npz')).is_file()}
    order = None
    if args.stage == 'g1':
        source = Path(__file__).resolve().parents[1]/'src/instanttrack/g1/drives.py'
        order = next(ast.literal_eval(n.value) for n in ast.parse(source.read_text()).body
                     if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'G1_JOINT_NAMES' for t in n.targets))
    if args.stage == 'human':
        archives = [[url('nvidia/GEAR-SONIC', HUMAN_REV, f'bones_seed_smpl/bones_seed_smpl.tar.part_a{c}') for c in 'abcdefg']]
    else:
        archives = [[url('bones-studio/seed', BONES_REV, 'g1.tar.gz', True)]]
    total, last = len(done), time.monotonic()
    with index_path.open('a', buffering=1) as index, ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = []
        def consume(future):
            nonlocal total, last
            r = future.result(); index.write(json.dumps(r)+'\n'); total += 1
            if time.monotonic()-last > 15:
                print(args.stage, 'indexed', total, r['clip'], flush=True); last = time.monotonic()
        for urls in archives:
            with RemoteParts(urls, os.environ['HF_TOKEN']) as raw, io.BufferedReader(raw, 1024*1024) as stream:
                with tarfile.open(fileobj=stream, mode='r|gz' if args.stage == 'g1' else 'r|') as archive:
                    suffix = {'human':'.pkl', 'g1':'.csv'}[args.stage]
                    for member in archive:
                        name = Path(member.name).stem
                        if not member.isfile() or not member.name.endswith(suffix) or name in done:
                            continue
                        pending.append(pool.submit(convert, args.stage, name, archive.extractfile(member).read(), str(destination), order))
                        if len(pending) >= args.workers*2:
                            consume(pending.pop(0))
        for future in pending:
            consume(future)
    (root/(args.stage+'_complete.json')).write_text(json.dumps({'indexed':total, 'finished':time.time()}))
    print(args.stage, 'complete:', total, flush=True)


def finalize(args):
    root = args.out
    for kind in ("human", "g1"):
        if not (root / f"{kind}_complete.json").is_file():
            raise ValueError(f"Finish the {kind} stage before finalizing a full corpus")
    def read(kind):
        return {r['clip']:r for r in map(json.loads, (root/(kind+'_index.jsonl')).read_text().splitlines())}
    human, robot = read('human'), read(args.robot)
    paired, excluded = [], []
    for name, r in sorted(robot.items()):
        h = human.get(name)
        reason = r.get('error') or ('missing human' if h is None else h.get('error'))
        if not reason:
            rn = int(np.floor((r['n']-1)/r['fps']/.02))+1
            difference = abs((rn-1)*.02-(h['n']-1)/h['fps'])
            if r['n'] < 2 or h['n'] < 2 or difference > 1/30+.02+1e-5:
                reason = f'duration mismatch / short clip ({difference:.6f}s)'
            elif abs(h['original_fps']-30) < 1e-5 and abs(r['fps']-120) < 1e-5 and len(range(0,r['n'],4)) != h['original_n']:
                reason = 'original 30 Hz frame-count mismatch'
        if not reason:
            try: split = split_for(name)
            except ValueError as e: reason = str(e)
        if reason:
            excluded.append({'clip':name, 'reason':reason})
        else:
            paired.append({**r, 'split':split, 'frames50':rn})
    category_file = root/'categories.csv'
    with category_file.open() as source:
        categories = {row['clip']: row['category'] for row in csv.DictReader(source)}
    groups = {}
    for r in paired:
        if r['split'] == 'validation':
            groups.setdefault(categories.get(r['clip'], 'other'), []).append(r['clip'])
    for group in groups.values(): group.sort(key=lambda n:hashlib.sha256(n.encode()).hexdigest())
    evaluation = []
    while len(evaluation) < 128 and any(groups.values()):
        for category in sorted(groups):
            if groups[category] and len(evaluation) < 128: evaluation.append(groups[category].pop())
    if len(evaluation) != 128: raise ValueError(f'Expected 128 validation clips; got {len(evaluation)}')
    splits = {s:[r['clip'] for r in paired if r['split']==s] for s in ('train','validation','test')}
    splits['eval128'] = evaluation
    for split, names in splits.items():
        out = root/'splits'/args.robot/split; out.mkdir(parents=True, exist_ok=True)
        name_set=set(names)
        for stale in out.glob('*.npz'):
            if stale.stem not in name_set: stale.unlink()
        for name in names:
            dest = out/(name+'.npz')
            if not dest.exists(): dest.symlink_to((root/args.robot/(name+'.npz')).resolve())
    manifest = {'robot':args.robot, 'sources':{'human':HUMAN_REV,'g1':BONES_REV},
                'counts':{s:len(n) for s,n in splits.items()}, 'splits':splits, 'paired':paired, 'excluded':excluded,
                'train_frames50':sum(r['frames50'] for r in paired if r['split']=='train'),
                'evaluation_selection':{'protocol':'round_robin_category_hash_v1','category_file':category_file.name,
                                        'metadata_revision':BONES_REV}}
    (root/(args.robot+'_manifest.json')).write_text(json.dumps(manifest, indent=2))
    print(json.dumps({'counts':manifest['counts'], 'excluded':len(excluded),
                      'train_hours':manifest['train_frames50']/50/3600}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--stage', choices=['human','g1','finalize','categories'], required=True)
    p.add_argument('--robot', choices=['g1'], default='g1')
    p.add_argument('--workers', type=int, default=6)
    args = p.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    if args.stage=='finalize':finalize(args)
    elif args.stage=='categories':categories(args)
    else:prepare(args)
