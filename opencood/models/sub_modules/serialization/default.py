import torch
from .z_order import xyz2key as z_order_encode_
from .z_order import key2xyz as z_order_decode_
from .hilbert import encode as hilbert_encode_
from .hilbert import decode as hilbert_decode_


@torch.inference_mode()
def encode(grid_coord, batch=None, depth=16, order="z"):
    # assert order in {"z", "z-trans", "hilbert", "hilbert-trans"}
    if order == "z":
        code = z_order_encode(grid_coord, depth=depth)
    elif order == "z-trans":
        code = z_order_encode(grid_coord[:, [1, 0, 2]], depth=depth)
    elif order == "hilbert":
        code = hilbert_encode(grid_coord, depth=depth)
    elif order == "hilbert-trans":
        code = hilbert_encode(grid_coord[:, [1, 0, 2]], depth=depth)
    elif order == "xyz":
        code = xyz_encode(grid_coord, depth=depth)
    elif order == "zxy":
        code = zxy_encode(grid_coord, depth=depth)
    else:
        raise NotImplementedError
    if batch is not None:
        batch = batch.long()
        code = batch << depth * 3 | code
    return code


@torch.inference_mode()
def decode(code, depth=16, order="z"):
    assert order in {"z", "hilbert"}
    batch = code >> depth * 3
    code = code & ((1 << depth * 3) - 1)
    if order == "z":
        grid_coord = z_order_decode(code, depth=depth)
    elif order == "hilbert":
        grid_coord = hilbert_decode(code, depth=depth)
    else:
        raise NotImplementedError
    return grid_coord, batch


def z_order_encode(grid_coord: torch.Tensor, depth: int = 16):
    x, y, z = grid_coord[:, 0].long(), grid_coord[:, 1].long(), grid_coord[:, 2].long()
    # we block the support to batch, maintain batched code in Point class
    code = z_order_encode_(x, y, z, b=None, depth=depth)
    return code


def z_order_decode(code: torch.Tensor, depth):
    x, y, z = z_order_decode_(code, depth=depth)
    grid_coord = torch.stack([x, y, z], dim=-1)  # (N,  3)
    return grid_coord


def hilbert_encode(grid_coord: torch.Tensor, depth: int = 16):
    return hilbert_encode_(grid_coord, num_dims=3, num_bits=depth)


def hilbert_decode(code: torch.Tensor, depth: int = 16):
    return hilbert_decode_(code, num_dims=3, num_bits=depth)




def xyz_encode(grid_coord: torch.Tensor, depth: int = 16):
    """
    对 grid_coord 进行 x→y→z 顺序编码（Lexicographic 顺序）

    Args:
        grid_coord: (N, 3) int tensor, 每个点的 (x, y, z) grid 坐标
        batch: (N,) optional tensor, 批次索引
        depth: 用于位移的最大深度（仅用于 batch 拼接）

    Returns:
        code: (N,) int64 tensor，表示 xyz 顺序的序列化编码
    """

    x = grid_coord[:, 0].long()
    y = grid_coord[:, 1].long()
    z = grid_coord[:, 2].long()

    max_y = y.max().item() + 1
    max_z = z.max().item() + 1

    code = x * max_y * max_z + y * max_z + z  # x→y→z 顺序编码


    return code



def zxy_encode(grid_coord: torch.Tensor, depth: int = 16):
    """
    对 grid_coord 进行 z→x→y 顺序编码，即 lexicographical 按照 z, x, y 排序

    Args:
        grid_coord: (N, 3) int tensor, 每个点的 (x, y, z) grid 坐标
        batch: (N,) optional tensor, 批次索引
        depth: 用于位移的最大深度（仅用于 batch 拼接）

    Returns:
        code: (N,) int64 tensor，表示 zxy 顺序的序列化编码
    """

    x = grid_coord[:, 0].long()
    y = grid_coord[:, 1].long()
    z = grid_coord[:, 2].long()

    max_x = x.max().item() + 1
    max_y = y.max().item() + 1

    code = z * max_x * max_y + x * max_y + y  # z-x-y 顺序编码

    return code


