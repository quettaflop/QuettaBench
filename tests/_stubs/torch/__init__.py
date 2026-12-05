"""CPU stand-in for the torch.cuda calls and tensor ops the drivers use, and for every other torch function qbench
calls a body-less one with the signature PyTorch documents for it, so a test refuses an argument torch does not list."""

import contextlib
import math
from collections import namedtuple
from types import SimpleNamespace

backends = SimpleNamespace(
    cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)), cudnn=SimpleNamespace(allow_tf32=True)
)

bfloat16, float16, float32 = "bfloat16", "float16", "float32"
_TopK = namedtuple("_TopK", "values indices")


def toy_logits(ids):
    """ids[p] + 1 wins by 0.5 over a vocab of max(ids) + 2."""
    vocab = max(ids) + 2
    return [[-0.5 * (v - t - 1) ** 2 for v in range(vocab)] for t in ids]


def log_softmax_row(row):
    top = max(row)
    norm = top + math.log(sum(math.exp(x - top) for x in row))
    return [x - norm for x in row]


class Tensor:
    def __init__(self, data):
        self.data = data

    def float(self):
        return self

    def tolist(self):
        return self.data

    def __getitem__(self, index):
        if isinstance(index, tuple):
            rows, col = index
            if isinstance(rows, slice):
                return Tensor([r[col] for r in self.data[rows]])
            return self.data[rows][col]
        return Tensor(self.data[index])

    def __sub__(self, other):
        return Tensor([a - b for a, b in zip(self.data, other.data)])

    def __rsub__(self, value):
        return Tensor([value - x for x in self.data])

    def __le__(self, value):
        return Tensor([x <= value for x in self.data])

    def nonzero(self, *, as_tuple=False):
        found = [i for i, x in enumerate(self.data) if x]
        return (Tensor(found),) if as_tuple else Tensor([[i] for i in found])

    def topk(self, k, dim=-1):
        order = [sorted(range(len(r)), key=lambda v, r=r: -r[v])[:k] for r in self.data]
        return _TopK(Tensor([[r[v] for v in o] for r, o in zip(self.data, order)]), Tensor(order))


def tensor(data, *, dtype=None, device=None, requires_grad=False, pin_memory=False):
    return Tensor(data)


# torch.log_softmax has no docstring; this is torch.softmax's documented form, which its schema shares.
def log_softmax(input, dim, *, dtype=None):
    return Tensor([log_softmax_row(r) for r in input.data])


def no_grad():
    return contextlib.nullcontext()


GPU_NAME = "STUB-GPU-48GiB"
GPU_BYTES = 48 * (1 << 30)


class _Props:
    total_memory = GPU_BYTES


def arange(start, end=None, step=1, *, out=None, dtype=None, layout=None, device=None, requires_grad=False): ...


# size, *sizes: torch's *size takes ints or one sequence, but at least one (torch.empty() is refused).
def empty(
    size,
    *sizes,
    out=None,
    dtype=None,
    layout=None,
    device=None,
    requires_grad=False,
    pin_memory=False,
    memory_format=None,
): ...


def empty_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None): ...


def index_select(input, dim, index, *, out=None): ...


def manual_seed(seed): ...


def matmul(input, other, *, out=None): ...


def ones(size, *sizes, out=None, dtype=None, layout=None, device=None, requires_grad=False): ...


def ones_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None): ...


def rand(
    size, *sizes, generator=None, out=None, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False
): ...


def randint(
    low, high, size, *, generator=None, out=None, dtype=None, layout=None, device=None, requires_grad=False
): ...


# torch.randint(high, size): the documented low=0 left out; size is required either way.
def _randint_from_0(
    high, size, *, generator=None, out=None, dtype=None, layout=None, device=None, requires_grad=False
): ...


randint.overloads = (randint, _randint_from_0)


def randn(
    size, *sizes, generator=None, out=None, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False
): ...


def randn_like(
    input, *, generator=None, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None
): ...


def rsqrt(input, *, out=None): ...


def set_float32_matmul_precision(precision): ...


def softmax(input, dim, *, dtype=None): ...


def topk(input, k, dim=None, largest=True, sorted=True, *, out=None): ...


def zeros(size, *sizes, out=None, dtype=None, layout=None, device=None, requires_grad=False): ...


def zeros_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None): ...


class device:
    def __init__(self, type, index=None): ...


class cuda:
    @staticmethod
    def get_device_name(device=None):
        return GPU_NAME

    @staticmethod
    def get_device_properties(device=None):
        return _Props()

    @staticmethod
    def current_stream(device=None): ...

    @staticmethod
    def device_count(): ...

    @staticmethod
    def empty_cache(): ...

    @staticmethod
    def get_device_capability(device=None): ...

    @staticmethod
    def is_available(): ...

    @staticmethod
    def set_device(device): ...

    @staticmethod
    def stream(stream): ...

    @staticmethod
    def synchronize(device=None): ...

    class CUDAGraph:
        def __init__(self, keep_graph=False): ...

    class Event:
        def __init__(self, enable_timing=False, blocking=False, interprocess=False, external=False): ...

    class Stream:
        def __init__(self, device=None, priority=0): ...

    class graph:
        def __init__(self, cuda_graph, pool=None, stream=None, capture_error_mode="global"): ...

    class nccl:
        @staticmethod
        def version(): ...


class distributed:
    class ReduceOp:
        SUM, PRODUCT, MIN, MAX = "sum", "product", "min", "max"

    class P2POp:
        def __init__(self, op, tensor, peer=None, group=None, tag=0, group_peer=None): ...

    @staticmethod
    def all_gather(tensor_list, tensor, group=None, async_op=False): ...

    @staticmethod
    def all_gather_into_tensor(output_tensor, input_tensor, group=None, async_op=False): ...

    @staticmethod
    def all_reduce(tensor, op=ReduceOp.SUM, group=None, async_op=False): ...

    @staticmethod
    def all_to_all_single(
        output, input, output_split_sizes=None, input_split_sizes=None, group=None, async_op=False
    ): ...

    @staticmethod
    def barrier(group=None, async_op=False, device_ids=None): ...

    @staticmethod
    def batch_isend_irecv(p2p_op_list): ...

    @staticmethod
    def broadcast_object_list(object_list, src=None, group=None, device=None, group_src=None): ...

    @staticmethod
    def destroy_process_group(group=None): ...

    @staticmethod
    def get_rank(group=None): ...

    @staticmethod
    def get_world_size(group=None): ...

    @staticmethod
    def init_process_group(
        backend=None,
        init_method=None,
        timeout=None,
        world_size=-1,
        rank=-1,
        store=None,
        group_name="",
        pg_options=None,
        device_id=None,
    ): ...

    @staticmethod
    def irecv(tensor, src=None, group=None, tag=0, group_src=None): ...

    @staticmethod
    def isend(tensor, dst=None, group=None, tag=0, group_dst=None): ...

    @staticmethod
    def new_group(
        ranks=None,
        timeout=None,
        backend=None,
        pg_options=None,
        use_local_synchronization=False,
        group_desc=None,
        device_id=None,
    ): ...

    @staticmethod
    def recv(tensor, src=None, group=None, tag=0, group_src=None): ...

    @staticmethod
    def reduce_scatter_tensor(output, input, op=ReduceOp.SUM, group=None, async_op=False): ...

    @staticmethod
    def send(tensor, dst=None, group=None, tag=0, group_dst=None): ...


class nn:
    class functional:
        @staticmethod
        def silu(input, inplace=False): ...


class ops:
    # vLLM's own op as its schema registers it: silu_and_mul(Tensor! result, Tensor input) -> ().
    class _C:
        @staticmethod
        def silu_and_mul(result, input): ...
