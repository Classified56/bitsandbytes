"""32-row randomized expert segments with a public per-layer command budget."""
import secrets
import time
import torch
from linear_backends import NpuPool

class ExpertNpu:
    def __init__(self, mode, seed=None):
        if mode not in ("baseline", "slots32", "fixed32"):
            raise ValueError(mode)
        if seed is not None:
            raise ValueError("Use fresh operating-system randomness for scheduling")
        self.mode = mode
        self.rng = secrets.SystemRandom()
        self.pool = NpuPool(32)
        self.buffers = []
        self.layer_stats = []

    def stage(self, weights):
        shapes = [(tuple(a.shape), tuple(b.shape)) for a,b in weights]
        if not self.buffers:
            self.buffers = [(self.pool.upload(a,False),self.pool.upload(b,False)) for a,b in weights]
            self.shapes = shapes
        else:
            assert self.shapes == shapes
            for (a,b),(ba,bb) in zip(weights,self.buffers):
                for source,target in ((a,ba),(b,bb)):
                    target.numpy_view().view("uint16").reshape(source.shape)[:] = source.contiguous().view(torch.uint16).numpy()

    def product(self, x, buffer, n):
        return self.pool.mm(x.float(), buffer, n, False).bfloat16()

    def project_batch(self, x, buffer, n):
        result = []
        for rows in x.split(32):
            count = len(rows)
            block = torch.nn.functional.pad(rows.float(), (0,0,0,32-count))
            result.append(self.product(block, buffer, n)[:count])
        return torch.cat(result)

    def forward(self, grouped, sizes, weights):
        assert sum(sizes) == len(grouped)
        start_time = time.perf_counter()
        self.stage(weights)
        staged_time = time.perf_counter()
        assignments, hidden = grouped.shape
        experts = len(sizes)
        ff = weights[0][0].shape[0]//2
        calls_before = self.pool.calls
        real_blocks = sum((n+31)//32 for n in sizes)
        public_budget = min(assignments, (assignments+experts*31)//32)
        assert real_blocks <= public_budget
        output = torch.empty_like(grouped)
        offset = 0
        if self.mode == "baseline":
            for expert, count in enumerate(sizes):
                if count:
                    a,b = self.project_batch(grouped[offset:offset+count],
                        self.buffers[expert][0],2*ff).chunk(2,dim=-1)
                    z = torch.nn.functional.silu(a)*b
                    output[offset:offset+count] = self.project_batch(z,self.buffers[expert][1],hidden)
                offset += count
            executed_blocks = real_blocks
        else:
            tasks = []
            for expert, count in enumerate(sizes):
                for local in range(0,count,32):
                    tasks.append((expert,offset+local,min(32,count-local)))
                offset += count
            if self.mode == "fixed32":
                tasks += [(self.rng.randrange(experts),0,0) for _ in range(public_budget-len(tasks))]
            self.rng.shuffle(tasks)
            executed_blocks = len(tasks)
            # Pack all slots before dispatch; every kernel input has 32 rows.
            packed = torch.zeros((executed_blocks,32,hidden),dtype=torch.float32)
            for slot,(_,start,count) in enumerate(tasks):
                if count:
                    packed[slot,:count] = grouped[start:start+count].float()
            returned = torch.empty((executed_blocks,32,hidden),dtype=grouped.dtype)
            for slot,(expert,_,_) in enumerate(tasks):
                a,b = self.product(packed[slot],self.buffers[expert][0],2*ff).chunk(2,dim=-1)
                z = torch.nn.functional.silu(a)*b
                returned[slot] = self.product(z,self.buffers[expert][1],hidden)
            for slot,(_,start,count) in enumerate(tasks):
                if count:
                    output[start:start+count] = returned[slot,:count]
        assert self.pool.calls-calls_before == executed_blocks*2
        self.layer_stats.append(dict(assignments=assignments,experts=experts,real_blocks=real_blocks,
            public_budget=public_budget,executed_blocks=executed_blocks,dummy_blocks=executed_blocks-real_blocks,
            commands=self.pool.calls-calls_before,stage_ms=(staged_time-start_time)*1000,
            total_ms=(time.perf_counter()-start_time)*1000))
        return output
