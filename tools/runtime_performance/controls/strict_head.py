"""Preserve Torch's energy reduction; fuse only exact FP32 elementwise work."""
import hashlib
import os
from pathlib import Path

import torch
import triton
import triton.language as tl


_exact_energy_enabled = False
_exact_energy_loaded = False
_exact_energy_hits = 0


def set_exact_energy(enabled):
    """Default-off internal backward experiment, with frozen primitive identity."""
    global _exact_energy_enabled, _exact_energy_loaded
    if enabled and not _exact_energy_loaded:
        library = Path(os.environ['SOUT_EXACT_ENERGY_LIBRARY'])
        assert hashlib.sha256(library.read_bytes()).hexdigest() == '26c64218c58cba543f551cb456191238187cbe2a842120cf44e9715cedcd11b0'
        assert torch.__version__ == '2.11.0+cu130' and torch._C._GLIBCXX_USE_CXX11_ABI
        torch.ops.load_library(str(library))
        _exact_energy_loaded = True
    _exact_energy_enabled = bool(enabled)


def exact_energy_hits():
    return _exact_energy_hits


@triton.jit
def _prepare(errors,scales,active,mapping,output,count,
             WIDTH:tl.constexpr,CHANNELS:tl.constexpr,BLOCK:tl.constexpr):
    # Full b80T1024 vocabulary tensors exceed signed32-bit indexing.
    offsets=tl.program_id(0).to(tl.int64)*BLOCK+tl.arange(0,BLOCK)
    mask=offsets<count
    row=offsets//WIDTH
    error=tl.load(errors+offsets,mask=mask,other=0.)
    scale=tl.load(scales+row,mask=mask,other=1.)
    enabled=tl.load(active+row,mask=mask,other=False)
    factor=tl.load(mapping+(offsets%WIDTH if CHANNELS!=1 else 0))
    bare=tl.where(enabled,tl.div_rn(error,scale),0.)
    tl.store(output+offsets,bare*factor,mask=mask)


def normalization(errors):
    """Original energy, active mask and scales, without a full prepared tensor."""
    assert errors.dtype==torch.float32 and errors.is_cuda and errors.is_contiguous()
    # Preserve the original reduction tree, active mask and scale. The optional
    # CUDA helper uses the same ATen tree with explicitly RN square input loads.
    global _exact_energy_hits
    if (_exact_energy_enabled and not errors.requires_grad and errors.numel() > 0
            and errors.data_ptr() % 16 == 0
            and errors.shape[-1] in [1, 3, 4, 7, 73, 128, 257, 50257, 128256]
            and torch.cuda.get_device_capability(errors.device) == (10, 3)):
        energy=torch.ops.sout_exact_energy.square_sum(errors)
        _exact_energy_hits += 1
    else:
        energy=errors.float().square().sum(dim=-1,keepdim=True)
    active=energy>0
    scale=torch.where(active,energy.sqrt(),torch.ones_like(energy)).to(errors.dtype)
    return scale,active


def prepare(errors,mapping):
    """Identical original Torch reduction and RN division, then mapping multiply."""
    assert mapping.dtype==errors.dtype and mapping.is_cuda and mapping.is_contiguous()
    assert mapping.numel() in [1,errors.shape[-1]]
    scale,active=normalization(errors)
    output=torch.empty_like(errors)
    block=4096
    _prepare[(triton.cdiv(errors.numel(),block),)](
        errors,scale,active,mapping,output,errors.numel(),
        WIDTH=errors.shape[-1],CHANNELS=mapping.numel(),BLOCK=block,
        num_warps=4,enable_fp_fusion=False)
    return scale,output,active
