# Copyright (c) 2026, Markus Knoche. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import hashlib
import io
import json
import pickle
import re
import zlib
from itertools import compress
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from waymo_validation_metrics import WaymoValidationMetrics


def pack_npy(a: np.ndarray, *, compress=True) -> bytes:
    a = np.asarray(a, dtype=np.float32, order='C')
    bio = io.BytesIO()
    np.save(bio, a, allow_pickle=False)
    raw = bio.getvalue()
    return zlib.compress(raw, level=3) if compress else raw


def seed_all(seed: int = 0):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _safe_str(x) -> str:
    if isinstance(x, bytes):
        try:
            return x.decode('utf-8')
        except Exception:
            return repr(x)
    if hasattr(x, 'item'):
        try:
            return str(x.item())
        except Exception:
            pass
    return str(x)


def _normalize_step(step: int, horizon: int) -> int:
    step = int(step)
    if step == -1:
        return horizon - 1
    if step < 0 or step >= horizon:
        raise IndexError(f'Requested step={step} out of bounds for T={horizon}')
    return step


def _normalize_heading_samples(head: torch.Tensor) -> torch.Tensor:
    if head.ndim == 3 and head.shape[-1] == 1:
        return head[..., 0]
    if head.ndim != 2:
        raise ValueError(
            f'Unexpected heading sample shape {tuple(head.shape)}, expected (N,S) or (N,S,1)'
        )
    return head


def _checkpoint_counter(path, label):
    match = re.search(rf'(?:^|-){label}=(\d+)(?:-|$)', path.stem)
    return int(match[1]) if match else None


def _resolve_checkpoint(root, model_name, epoch=None, checkpoint=None):
    if checkpoint is not None:
        if epoch is not None:
            raise ValueError('Pass one of --checkpoint and --epoch.')
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Checkpoint does not exist: {checkpoint}')
        return checkpoint

    model_dir = root / model_name
    candidates = [path for path in model_dir.glob('*.ckpt') if path.is_file()]
    if epoch is not None:
        candidates = [path for path in candidates if _checkpoint_counter(path, 'epoch') == epoch]
    elif (model_dir / 'last.ckpt').is_file():
        return model_dir / 'last.ckpt'
    if not candidates:
        selection = f' for epoch {epoch}' if epoch is not None else ''
        raise FileNotFoundError(f'No .ckpt files{selection} in {model_dir}. Pass --checkpoint PATH.')

    def order(path):
        step = _checkpoint_counter(path, 'step')
        checkpoint_epoch = _checkpoint_counter(path, 'epoch')
        return (
            -1 if step is None else step,
            -1 if checkpoint_epoch is None else checkpoint_epoch,
            path.stat().st_mtime_ns,
            path.name,
        )

    return max(candidates, key=order)


def get_newest_checkpoint_path(root, model_name):
    return _resolve_checkpoint(root, model_name)


def load_model(root, model_name, epoch=None, *, checkpoint=None):
    from predictors import DonutNLL

    ckpt_path = _resolve_checkpoint(root, model_name, epoch, checkpoint)
    print('Loading', ckpt_path)
    return DonutNLL.load_from_checkpoint(ckpt_path, map_location='cpu').eval()


def get_dataloader(root, dataset, split='val', batch_size=1, num_workers=5, max_scenes=None):
    from torch.utils.data import Subset
    from torch_geometric.loader import DataLoader

    from datasets import ArgoverseV2Dataset, WaymoDataset
    from datamodules import DEFAULT_WAYMO_TRANSFORM

    if dataset == 'av2':
        dataset = ArgoverseV2Dataset(
            root=root / dataset,
            split=split,
        )
    elif dataset == 'waymo':
        dataset = WaymoDataset(
            root=root / dataset,
            split=split,
            transform=DEFAULT_WAYMO_TRANSFORM,
        )
    else:
        raise ValueError(f'Unsupported dataset: {dataset}')
    if not len(dataset):
        raise FileNotFoundError(f'No processed scenes in {dataset.processed_dir} for {split}.')
    if max_scenes is not None:
        dataset = Subset(dataset, range(min(max_scenes, len(dataset))))
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)


@torch.inference_mode()
def build_sample_pickle(
    model_name: str,
    *,
    ckpt_root: Path,
    data_root: Path,
    save_dir: Path,
    epoch: Optional[int] = None,
    split: str = 'val',
    num_samples: int = 3000,
    batch_size: int = 8,
    num_workers: int = 5,
    seed: int = 0,
    max_scenes: Optional[int] = None,
    checkpoint: Optional[Path] = None,
    metrics_only: bool = False,
    save_waymo_predictions: bool = False,
) -> Path:
    from tqdm import tqdm

    if max_scenes is not None and max_scenes < 1:
        raise ValueError('--max_scenes must be positive.')
    if num_samples < 1:
        raise ValueError('--num_samples must be positive.')
    seed_all(seed)
    checkpoint = _resolve_checkpoint(ckpt_root, model_name, epoch, checkpoint)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(ckpt_root, model_name, checkpoint=checkpoint).to(device)
    dataset = model.map_encoder.dataset
    waymo_validation = dataset == 'waymo' and split == 'val'
    if (metrics_only or save_waymo_predictions) and not waymo_validation:
        raise ValueError('--metrics_only and --save_waymo_predictions require Waymo validation.')
    if save_waymo_predictions and (model.num_modes < 6 or model.t_pred != 80):
        raise ValueError('Waymo prediction export requires at least six modes and 80 future frames.')
    metrics = WaymoValidationMetrics() if metrics_only or save_waymo_predictions else None
    scene_ids = hashlib.sha256()

    samples_steps = (29, 49, 79) if dataset == 'waymo' else (59,)

    epoch_str = f'-epoch_{epoch}' if epoch is not None else ''
    output_path = save_dir / f'{model_name}{epoch_str}-{split}.pkl'
    output_path.parent.mkdir(parents=True, exist_ok=True)

    loader = get_dataloader(
        data_root, dataset, split=split, batch_size=batch_size,
        num_workers=num_workers, max_scenes=max_scenes,
    )

    total_scenes = 0
    total_agents = 0

    samples_db = {}
    prediction_db = {}

    for batch in tqdm(loader, desc='Evaluating scenes'):
        if metrics is not None:
            for scenario_id in batch.scenario_id:
                scene_ids.update((_safe_str(scenario_id) + '\n').encode())
        eval_mask = batch['agent']['category'] >= 3
        if not torch.any(eval_mask):
            continue

        batch = batch.to(device)
        device_mask = eval_mask.to(device)
        pred = model(batch)[-1][0][device_mask]

        pi = pred.pi
        if pi.ndim == 3:
            pi = pi[:, :, -1]
        pos_mean = pred.position_mean
        if metrics is not None:
            future = slice(model.t_hist, model.t_hist + pos_mean.shape[2])
            target = batch['agent']['position'][device_mask, future, :2]
            valid = batch['agent']['predict_mask'][device_mask, future]
            metrics.update(pos_mean, pi, target, valid)

        batch_ids = batch['agent']['batch'][device_mask].cpu()
        total_agents += len(batch_ids)
        total_scenes += len(batch_ids.unique())
        if metrics_only and not save_waymo_predictions:
            continue

        flat_ids = [x for xs in batch['agent']['id'] for x in xs]
        agent_ids = [_safe_str(a) for a in compress(flat_ids, eval_mask)]
        pi = pi.cpu()
        pos_mean = pos_mean.cpu()

        for batch_id, scenario_id in enumerate(batch.scenario_id):
            scene_mask = batch_ids == batch_id
            if not torch.any(scene_mask):
                continue

            scene_key = _safe_str(scenario_id)
            scene_pi = pi[scene_mask]
            scene_pos_mean = pos_mean[scene_mask]
            scene_agent_ids = list(compress(agent_ids, scene_mask))

            if dataset == 'waymo' and scene_pi.shape[1] > 6:
                scene_pi, modes = scene_pi.topk(6, dim=1)
                scene_pi = scene_pi / scene_pi.sum(dim=1, keepdim=True)
                scene_pos_mean = scene_pos_mean[torch.arange(len(modes))[:, None], modes]
            if save_waymo_predictions:
                # Waymo scoring uses frames 5, 10, ..., 80 of the 10 Hz future.
                prediction_db[scene_key] = {
                    agent_id: {'pos': pack_npy(position.numpy()), 'pi': pack_npy(score.numpy())}
                    for agent_id, position, score in zip(
                        scene_agent_ids, scene_pos_mean[:, :, 4::5], scene_pi,
                    )
                }
            if metrics_only:
                continue

            scene_pred = pred[scene_mask.to(device)]
            horizon = scene_pos_mean.shape[2]
            steps = [_normalize_step(step, horizon) for step in samples_steps]
            sample_pos_steps = []
            sample_head_steps = []
            for step in steps:
                step_pos, step_head = scene_pred.sample_t(step, num_samples)
                sample_pos_steps.append(step_pos.cpu().numpy())
                sample_head_steps.append(_normalize_heading_samples(step_head).cpu().numpy())
            sampled_pos = np.stack(sample_pos_steps, axis=2)
            sampled_head = np.stack(sample_head_steps, axis=2)
            samples_db[scene_key] = {
                agent_id: {
                    'samples_pos': pack_npy(sampled_pos[i]),
                    'samples_head': pack_npy(sampled_head[i]),
                    'naive_pos': pack_npy(scene_pos_mean[i][:, steps, :].numpy()),
                    'naive_pi': pack_npy(scene_pi[i].numpy()),
                }
                for i, agent_id in enumerate(scene_agent_ids)
            }

    if not total_agents:
        raise ValueError('No target agents found in the selected scenes.')
    if not metrics_only:
        with output_path.open('wb') as handle:
            pickle.dump(samples_db, handle)
        print(f'Saved {total_scenes} scenes / {total_agents} agents to {output_path}')
    predictions_path = None
    if save_waymo_predictions:
        predictions_path = output_path.with_suffix('.predictions.pkl')
        with predictions_path.open('wb') as handle:
            pickle.dump(prediction_db, handle)
        print(f'Saved native predictions to {predictions_path}')
    if metrics is not None:
        counts, results = metrics.result()
        training_steps = getattr(model, 'loaded_checkpoint_step', None)
        if training_steps is None:
            training_steps = _checkpoint_counter(checkpoint, 'step')
        training = {
            key: model.hparams.get(key)
            for key in (
                'seed', 'batch_size', 'devices', 'nodes', 'acc_batch_size',
                'max_steps', 'data_root', 'init_checkpoint', 'num_modes',
                't_hist', 't_pred', 't_per_tok', 'hidden_dim', 'refine', 'overpredict',
                'map_enc_layers', 'map_enc_radius', 'edge_limit', 'dec_attn_order',
                'dec_attn_repetitions', 'dec_radius_r', 'dec_radius_s', 'position_distribution',
                'loss_type', 'target_loss_only', 'lr', 'weight_decay', 'decay_epochs',
            )
        }
        if isinstance(training['data_root'], Path):
            training['data_root'] = str(training['data_root'])
        report = {
            'model_name': model_name,
            'checkpoint': str(checkpoint.resolve()),
            'training_steps': training_steps,
            'lambda_smooth': float(model.lambda_smooth),
            'prediction_file': predictions_path.name if predictions_path is not None else None,
            'training': training,
            'evaluation': {
                'dataset': dataset,
                'split': split,
                'data_root': str(data_root.resolve()),
                'seed': seed,
                'batch_size': batch_size,
                'max_scenes': max_scenes,
                'modes': model.num_modes,
                'future_steps': model.t_pred,
                'dt_seconds': metrics.dt,
                'sample_count': None if metrics_only else num_samples,
            },
            'coverage': {
                'scenes_seen': len(loader.dataset),
                'scenes_with_targets': total_scenes,
                'target_agents': total_agents,
                'ordered_scene_ids_sha256': scene_ids.hexdigest(),
                **counts,
            },
            'metrics': results,
        }
        metrics_path = output_path.with_suffix('.metrics.json')
        metrics_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(f'Saved validation metrics to {metrics_path}')
        if metrics_only:
            return metrics_path

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate or sample a DONUT checkpoint.')
    parser.add_argument('model_name', type=str)
    parser.add_argument('--ckpt_root', type=str, default='ckpts')
    parser.add_argument('--data_root', type=str, default='data')
    parser.add_argument('--save_dir', type=str, default='samples')
    checkpoint_group = parser.add_mutually_exclusive_group()
    checkpoint_group.add_argument('--epoch', type=int, default=None)
    checkpoint_group.add_argument('--checkpoint', type=Path)
    parser.add_argument('--split', type=str, default='val')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=5)
    parser.add_argument('--num_samples', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max_scenes', type=int, help='Evaluate the first N dataset scenes.')
    parser.add_argument('--metrics_only', action='store_true', help='Skip stochastic samples.')
    parser.add_argument(
        '--save_waymo_predictions', action='store_true',
        help='Export native modes at 2 Hz for Waymo scoring.',
    )
    args = parser.parse_args()

    build_sample_pickle(
        args.model_name,
        ckpt_root=Path(args.ckpt_root),
        data_root=Path(args.data_root),
        save_dir=Path(args.save_dir),
        epoch=args.epoch,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_samples=args.num_samples,
        seed=args.seed,
        max_scenes=args.max_scenes,
        checkpoint=args.checkpoint,
        metrics_only=args.metrics_only,
        save_waymo_predictions=args.save_waymo_predictions,
    )


if __name__ == '__main__':
    main()
