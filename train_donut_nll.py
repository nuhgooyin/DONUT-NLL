# Copyright (c) 2025-2026, Markus Knoche. All rights reserved.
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
from pathlib import Path

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, TQDMProgressBar
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.strategies import DDPStrategy

from datamodules import ArgoverseV2DataModule, WaymoDataModule
from predictors import DonutNLL


def load_args():

    parser = argparse.ArgumentParser()
    parser.add_argument('--name', type=str, default='donut-nll')
    parser.add_argument('--dataset', type=str, default='waymo')
    parser.add_argument('--data_root', type=str, default='data')
    parser.add_argument('--ckpt_root', type=str, default='ckpts')
    parser.add_argument('--log_root', type=str, default='csv_logs')
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--num_workers', type=int, default=15)
    parser.add_argument('--devices', type=int, default=1)
    parser.add_argument('--nodes', type=int, default=1)
    parser.add_argument('--max_epochs', type=int, default=30)
    parser.add_argument('--max_steps', type=int, default=-1)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--no_resume', action='store_true', help='Fail if this run already has a checkpoint.')
    parser.add_argument('--init_checkpoint', help='Initialize model weights from a trusted checkpoint.')
    parser.add_argument('--checkpoint_every_n_steps', type=int, default=0)
    parser.add_argument('--limit_val_batches', type=int)
    parser.add_argument('--log_every_n_steps', type=int, default=50)
    parser.add_argument('--tqdm_update', type=int, default=1)
    parser.add_argument('--job_id', type=int, default=-1)

    DonutNLL.add_model_specific_args(parser)

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    torch.set_float32_matmul_precision('medium')
    args = load_args()
    if args.seed is not None:
        pl.seed_everything(args.seed, workers=True)

    args.data_root = str(Path(args.data_root) / args.dataset)
    if args.dataset.startswith('waymo'):
        args.t_hist = 11
        args.t_pred = 80

    ckpt_root = Path(args.ckpt_root) / args.name
    final_ckpt = ckpt_root / 'last.ckpt'
    ckpt_path = final_ckpt if final_ckpt.is_file() else max(
        (path for path in ckpt_root.glob('*.ckpt') if path.is_file()),
        key=lambda path: path.stat().st_mtime_ns,
        default=None,
    )
    if (args.no_resume or args.init_checkpoint is not None) and ckpt_path is not None:
        raise ValueError(f'Choose a new run name; {args.name!r} already has a checkpoint: {ckpt_path}')

    total_batch_size = args.batch_size * args.devices * args.nodes
    if total_batch_size > args.acc_batch_size:
        args.acc_batch_size = total_batch_size
        print(f'Set effective batch size to {total_batch_size}')
    if args.acc_batch_size % total_batch_size != 0:
        raise ValueError('acc_batch_size must be divisible by batch_size * devices * nodes')
    acc_batches = args.acc_batch_size // total_batch_size

    print(args.name)
    model = DonutNLL(**vars(args))
    if args.init_checkpoint is not None:
        # Donut checkpoints may include Path objects in Lightning hyperparameters.
        checkpoint = torch.load(args.init_checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
        print(f'Initialized model weights from {args.init_checkpoint}')

    if args.dataset == 'av2':
        datamodule = ArgoverseV2DataModule(**vars(args))
    elif args.dataset == 'waymo':
        datamodule = WaymoDataModule(**vars(args))
    else:
        raise ValueError(f'{args.dataset} is not a valid dataset')

    callbacks = [
        ModelCheckpoint(ckpt_root, monitor='epoch', save_top_k=10, mode='max'),
        TQDMProgressBar(refresh_rate=args.tqdm_update),
    ]
    if args.checkpoint_every_n_steps:
        callbacks.append(ModelCheckpoint(
            ckpt_root,
            every_n_train_steps=args.checkpoint_every_n_steps,
            save_top_k=0,
            save_last=True,
            enable_version_counter=False,
        ))
    logger = CSVLogger(Path(args.log_root), args.name)

    trainer = pl.Trainer(
        devices=args.devices,
        num_nodes=args.nodes,
        strategy=DDPStrategy(gradient_as_bucket_view=True, find_unused_parameters=True),
        callbacks=callbacks,
        accumulate_grad_batches=acc_batches,
        logger=logger,
        log_every_n_steps=args.log_every_n_steps,
        limit_val_batches=args.limit_val_batches,
        max_epochs=args.max_epochs,
        max_steps=args.max_steps,
    )
    trainer.fit(model, datamodule, ckpt_path=ckpt_path)

    trainer.save_checkpoint(final_ckpt)
    if trainer.is_global_zero:
        print(f'Saved {final_ckpt} at optimizer step {trainer.global_step}')
