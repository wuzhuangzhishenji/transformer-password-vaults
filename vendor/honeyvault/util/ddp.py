from typing import Any
from functools import wraps
import logging
import os
import torch
import torch.multiprocessing as mp
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
# from pytorch_lightning.strategies.ddp import DDPStrategy
# from pytorch_lightning.strategies.ddp_spawn import DDPSpawnStrategy
from pytorch_lightning.overrides.distributed import UnrepeatedDistributedSampler
from pytorch_lightning.strategies import DeepSpeedStrategy
from tqdm import tqdm

# from . import logging_config

logger = logging.getLogger(__name__)

USE_DDP = torch.cuda.is_available() and torch.cuda.device_count() > 1
USE_PL_TRAINER = False

#! 20% speed up, but lost precision, sometimes %5 error
TORCH_PRECISION = 'high'
torch.set_float32_matmul_precision(TORCH_PRECISION)

def cat_list(lists: list[list] | tuple[list]):
    return [x for l in lists for x in l]

def cat_list_or_tensor(l: tuple[list] | tuple[torch.Tensor]) -> list:
    if len(l) == 0:
        return l
    if isinstance(l[0], torch.Tensor):
        return torch.cat(l).tolist()
    else:
        return cat_list(l)

def resort(index: list[int], *lists: list[list]) -> list[list]:
    if not all(len(l) == len(index) for l in lists):
        raise RuntimeError('all tensors/lists in predict results must have their length equal to batch size')
    result = [[None] * len(index) for _ in range(len(lists))]
    for i, origin_i in enumerate(index):
        for result_l, l in zip(result, lists):
            result_l[origin_i] = l[i]
    return result


class IndexedDataset(Dataset):
    def __init__(self, dataset: Dataset):
        self.indices = torch.arange(0, len(dataset))
        self.dataset = dataset

    def __getitem__(self, key):
        return self.indices[key], self.dataset[key]

    def __len__(self):
        return len(self.dataset)


class IndexedCollateFn:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, indexed_batch, *args, **kwargs):
        index, batch = zip(*indexed_batch)
        return torch.tensor(index, dtype=torch.long), self.fn(batch, *args, **kwargs)


def auto_ddp_predict_step(fn):
    if USE_DDP:
        @wraps(fn)
        def wrapper(self, index_batch, batch_idx):
            index, batch = index_batch
            return index, *fn(self, batch, batch_idx)
        return wrapper
    else:
        return fn

def get_ddp_dataloader(rank, world_size, *args, **kwargs):
    args = list(args)
    if len(args) == 0:
        args = [kwargs.pop('dataset')]
    args[0] = IndexedDataset(args[0])
    if 'collate_fn' in kwargs:
        kwargs['collate_fn'] = IndexedCollateFn(kwargs['collate_fn'])
    if world_size is not None:
        kwargs['sampler'] = UnrepeatedDistributedSampler(args[0], world_size, rank, False)
    kwargs['shuffle'] = False
    return DataLoader(*args, **kwargs)


@torch.inference_mode()
def worker(
    rank: int,
    world_size: int,
    model: pl.LightningModule,
    dataloader_args: list[Any],
    dataloader_kwargs: dict[str, Any],
    prog_bar: bool,
    events: list[mp.Event],
    result_queue: mp.Queue
):
    # result_queue.put([[rank], [1]])
    # result_queue.put(torch.tensor([[rank], [1]], device='cpu'))
    # print('rank', rank, 'after put')
    # return

    assert torch.get_float32_matmul_precision() == TORCH_PRECISION
    model.eval()
    device = torch.device(rank)
    model = model.to(device, non_blocking=True)
    dataloader = get_ddp_dataloader(rank, world_size, *dataloader_args, **dataloader_kwargs)
    if rank == world_size - 1:
        dataloader = tqdm(dataloader, f'Predict dataloader {rank}', disable=not prog_bar)

    result = []
    for batch_idx, batch in enumerate(dataloader):
        batch = [x.to(device, non_blocking=True) for x in batch]
        output = model.predict_step(batch, batch_idx)
        output = [x.cpu() if isinstance(x, torch.Tensor) else x for x in output]
        result.append(output)
    result_queue.put((rank, [
        torch.cat(l).cpu().share_memory_() if isinstance(l[0], torch.Tensor) else cat_list(l)
        for l in zip(*result)
    ]))
    del model
    del result
    events[rank].wait()


def auto_ddp_predict(model: pl.LightningModule, *dataloader_args, prog_bar: bool = True, **dataloader_kwargs) -> list[list]:
    if USE_DDP:
        logger.info('multiple GPU detected, predict in DDP spawn mode')
        world_size = torch.cuda.device_count()
        spawn_ctx = mp.get_context('spawn')
        queue = spawn_ctx.SimpleQueue()
        events = [spawn_ctx.Event() for _ in range(world_size)]
        ctx: mp.ProcessContext = mp.spawn(worker, (world_size, model, list(dataloader_args), dataloader_kwargs, prog_bar, events, queue), world_size, False)
        result = []
        for _ in range(world_size):
            rank, single_process_result = queue.get()
            result.append([t.clone() if isinstance(t, torch.Tensor) else t for t in single_process_result])
            del single_process_result
            events[rank].set()
        queue.close()
        while not ctx.join():
            pass

        index, *lists = [cat_list_or_tensor(l) for l in zip(*result)]
        return resort(index, *lists)
    elif USE_PL_TRAINER:
        trainer = pl.Trainer(
            devices=1,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            logger=False,
            enable_progress_bar=prog_bar,
        )
        dataloader = DataLoader(*dataloader_args, **dataloader_kwargs)
        result_queue = trainer.predict(model, dataloader)
        lists = [cat_list_or_tensor(l) for l in zip(*result_queue)]
        return lists
    else:
        # with torch.no_grad():
        with torch.inference_mode():
            model.eval()
            device = torch.device('cuda:0')
            model = model.to(device, non_blocking=True)
            dataloader = DataLoader(*dataloader_args, **dataloader_kwargs)
            dataloader = tqdm(dataloader, 'Predicting', disable=not prog_bar, delay=3)
            result = []
            for batch_idx, batch in enumerate(dataloader):
                if isinstance(batch, torch.Tensor):
                    batch = batch.to(device, non_blocking=True)
                else:
                    batch = [x.to(device, non_blocking=True) for x in batch]
                output = model.predict_step(batch, batch_idx)
                output = [x.cpu() if isinstance(x, torch.Tensor) else x for x in output]
                result.append(output)
            lists = [cat_list_or_tensor(l) for l in zip(*result)]
            return lists


class AutoDDPTrainer:
    joined = False

    @classmethod
    def raise_if_joined(cls):
        if cls.joined:
            raise RuntimeError(f'{cls.__name__} can no longer be used once joined')

    def __init__(self, **kwargs):
        self.raise_if_joined()

        self.trainer = pl.Trainer(
            accelerator="auto",
            devices="auto",
            # strategy=DeepSpeedStrategy(stage=1, config="deepspeed_config.json"),
            strategy="auto",
            # strategy=DDPSpawnStrategy(static_graph=True) if torch.cuda.device_count() > 1 else None,
            **kwargs
        )
        if self.trainer.logger is not None:
            self.trainer.logger._default_hp_metric = None
        self.addition_env_keys = set()

    @property
    def use_ddp(self):
        return torch.cuda.is_available() and torch.cuda.device_count() > 1

    def fit(self, *args, **kwargs):
        self.raise_if_joined()

        env_keys = set(os.environ.keys())
        self.trainer.fit(*args, **kwargs)
        self.addition_env_keys |= set(os.environ.keys()) - env_keys

    def fit_and_join(self, *args, **kwargs):
        self.fit(*args, **kwargs)
        self.join()

    @staticmethod
    def gather(obj: list, rank: int, world_size: int) -> list | None:
        temp = [None for _ in range(world_size)] if rank == 0 else None
        dist.gather_object(obj, temp)
        return cat_list(temp) if rank == 0 else None

    def predict(self, model: pl.LightningModule, *dataloader_args, **dataloader_kwargs) -> list[list] | list[None]:
        if self.use_ddp:
            self.raise_if_joined()
            dataloader = get_ddp_dataloader(None, None, *dataloader_args, **dataloader_kwargs)

            env_keys = set(os.environ.keys())
            result = self.trainer.predict(model, dataloader)
            self.addition_env_keys |= set(os.environ.keys()) - env_keys
            lists = [cat_list_or_tensor(l) for l in zip(*result)]

            rank, world_size = dist.get_rank(), dist.get_world_size()
            lists = [self.gather(l, rank, world_size) for l in lists]

            if self.is_main_process():
                return resort(*lists)
            else:
                return lists[1:]
        else:
            dataloader = DataLoader(*dataloader_args, **dataloader_kwargs)
            result_queue = self.trainer.predict(model, dataloader)
            lists = [cat_list_or_tensor(l) for l in zip(*result_queue)]
            return lists

    @staticmethod
    def is_main_process():
        return not dist.is_initialized() or dist.get_rank() == 0

    def join(self):
        if dist.is_initialized():
            if dist.get_rank() > 0:
                exit(0)
            dist.destroy_process_group()
            for key in self.addition_env_keys:
                del os.environ[key]
            self.__class__.joined = True
