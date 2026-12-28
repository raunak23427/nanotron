"""Validation-only stress test for Nanotron #479."""
from datetime import timedelta
from pathlib import Path
import os
import tempfile
import time

import numpy as np
import torch.distributed as dist
import torch.multiprocessing as mp
from nanotron.tp_loader import TPDataLoader


class Source:
    def __init__(self, rank):
        self.rank = rank

    def __len__(self):
        return 257

    def __getitem__(self, index):
        assert self.rank % 2 == 0, "non-reader accessed dataset"
        return index + 10000 * self.rank


def collate(rows):
    x = np.array(rows, dtype=np.int64)[:, None] + np.arange(8192)
    return {"input_ids": x, "mask": x % 3 == 0, "labels": x.astype(np.int32)}


def run(rank, uri):
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=4, timeout=timedelta(seconds=90))
    try:
        groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        group = groups[rank // 2]
        for workers in (0, 2):
            loader = TPDataLoader(Source(rank), tp_group=group, batch_size=4, num_workers=workers,
                                  batch_bytes=4 * 8192 * 13, collate_fn=collate)
            first = None
            count = 0
            for i, batch in enumerate(loader):
                if i == 0:
                    first = batch
                if rank % 2 and i % 5 == 0:
                    time.sleep(.01)
                start = (rank // 2) * 20000 + count
                reference = collate(range(start, start + min(4, 257 - count)))
                for name, value in reference.items():
                    np.testing.assert_array_equal(batch[name], value, strict=True)
                count += len(batch["input_ids"])
            assert count == 257
            assert first["input_ids"][0, 0] == (rank // 2) * 20000
            print("PASS rank", rank, "workers", workers, "samples", count, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        before = set(os.listdir("/dev/shm"))
        mp.spawn(run, args=((Path(tmp)/"store").as_uri(),), nprocs=4)
        assert not (set(os.listdir("/dev/shm")) - before)
