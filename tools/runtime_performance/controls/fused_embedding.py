"""Isolated physical embedding prototype; not installed in any trainer.

Fuse a first-attempt prefix on a private RNG snapshot. Commit only if no
prefix output clipped. Always execute the last chunk through original native
IO, preserving its final scratch/NM state. Overflow executes the whole original
read from the untouched default RNG pool.
"""
import ctypes
import weakref

import torch

from speculative_embedding import Controls, read_prepared


class IO(ctypes.Structure):
    _fields_=[(name,ctypes.c_float) for name in [
        'input_bound','input_resolution','noise','output_bound',
        'output_resolution','output_scale']]+[('test_negative',ctypes.c_int)]


def f32(value):
    return ctypes.c_float(value).value


def resolution(value,bound):
    value=f32(value)
    value=f32(1/value) if value>1 else max(value,0.)
    return f32(value*f32(2*f32(bound)))


class FusedEmbedding:
    def __init__(self,tile,ids,library_path,chunk_size=128):
        from aihwkit.simulator.tiles.periphery import TileWithPeriphery
        assert tile.non_blocking and not tile.in_trans and not tile.out_trans and not tile.analog_bias
        assert ids.dtype==torch.int64 and ids.is_cuda and ids.is_contiguous()
        assert ids.numel()>=2*chunk_size and ids.numel()%chunk_size==0
        assert getattr(tile.pre_backward,'__func__',None) is TileWithPeriphery.pre_backward
        assert getattr(tile.post_backward,'__func__',None) is TileWithPeriphery.post_backward
        io=tile.rpu_config.backward
        assert str(io.bound_management).lower().endswith('iterative') and not io.bm_per_vector
        assert str(io.noise_management).lower().replace('_','').endswith('absmax') and io.nm_thres==0
        assert 'onepass' in str(io.mv_type).lower().replace('_','') and not io.is_perfect
        assert io.inp_bound==1 and io.inp_noise==0 and not io.inp_sto_round and io.inp_asymmetry==0
        assert not io.out_sto_round and io.out_asymmetry==0 and io.out_noise>=0
        assert io.out_noise_std==io.out_nonlinearity==io.out_nonlinearity_std==io.slope_calibration==0
        assert io.w_noise==io.ir_drop==io.r_series==io.w_read_asymmetry_dtod==io.v_offset_std==0
        assert not getattr(io,'v_offset_vec',[])
        self.tile=weakref.proxy(tile)
        self.raw_tile=tile.tile
        self.io=IO(io.inp_bound,resolution(io.inp_res,io.inp_bound),io.out_noise,
                   io.out_bound,resolution(io.out_res,io.out_bound),io.out_scale,
                   int(io.bm_test_negative_bound))
        self.io_config=repr(io)
        self.chunk_size=chunk_size
        self.shape=tuple(ids.shape)
        self.weights=tile._get_tile_weights_ref().detach()
        assert self.weights.shape==(tile.out_size,tile.in_size)
        assert self.weights.stride()==(1,tile.out_size)
        assert self.weights.dtype==torch.float32 and self.weights.is_cuda
        self.mapping=tile.get_mapping_scales().reshape(-1).clone()
        self.validate(tile.get_mapping_scales().reshape(-1))
        self.controls=Controls()
        self.stream=torch.cuda.current_stream(ids.device)
        self.library=ctypes.CDLL(str(library_path))
        assert self.library.sout_fused_embedding_state_bytes()==48
        self.launch=self.library.sout_fused_embedding_prefix
        self.launch.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]+[ctypes.c_size_t]*5+[
            ctypes.c_void_p,ctypes.c_void_p,IO,ctypes.c_int,ctypes.c_void_p]
        self.output=torch.empty((ids.numel(),tile.in_size),device=ids.device,dtype=torch.float32)
        self.flag=torch.zeros(1,device=ids.device,dtype=torch.int32)
        runtime=ctypes.CDLL('libcudart.so.12')
        maximum=ctypes.c_int()
        assert runtime.cudaDeviceGetAttribute(ctypes.byref(maximum),1,ids.device.index)==0
        props=torch.cuda.get_device_properties(ids.device)
        # Original InputOutputManager: threads512; cap SMs*(maxBlock/512).
        blocks=min((tile.in_size*chunk_size+511)//512,
                   props.multi_processor_count*(maximum.value//512))
        self.logical_threads=blocks*512
        # Original pair specialization is ineligible at this embedding geometry.
        assert tile.in_size*chunk_size//self.logical_threads<4
        self.first_output=self.original(ids)
        self.context=self.controls.lib.sout_graph_last_context()
        pointer,size=self.controls.pool(self.context,self.stream.cuda_stream)
        assert pointer and size>=min(self.logical_threads,tile.in_size*chunk_size)*48
        self.private=torch.empty(size,device=ids.device,dtype=torch.uint8)
        self.fast_reads=self.fallback_reads=0

    def validate(self,mapping):
        assert mapping.dtype==torch.float32 and mapping.is_cuda and mapping.is_contiguous()
        assert mapping.numel() in [1,self.tile.out_size]
        assert bool((torch.isfinite(mapping)&(mapping>=torch.finfo(torch.float32).tiny)).all())
        assert bool(torch.isfinite(self.weights).all())

    def original(self,ids):
        return read_prepared(self.tile,ids,self.tile.get_mapping_scales().reshape(-1),
                             self.weights,self.chunk_size,self.controls)

    def __call__(self,ids):
        assert tuple(ids.shape)==self.shape and ids.dtype==torch.int64 and ids.is_contiguous()
        assert torch.cuda.current_stream(ids.device)==self.stream
        assert self.tile.tile is self.raw_tile
        assert self.tile._get_tile_weights_ref().data_ptr()==self.weights.data_ptr()
        assert repr(self.tile.rpu_config.backward)==self.io_config
        mapping=self.tile.get_mapping_scales().reshape(-1)
        self.validate(mapping)
        assert mapping.shape==self.mapping.shape
        self.mapping.copy_(mapping)
        pointer,size=self.controls.pool(self.context,self.stream.cuda_stream)
        assert size>=self.private.numel()
        self.controls.copy(self.private.data_ptr(),pointer,self.private.numel(),self.stream.cuda_stream)
        self.flag.zero_()
        code=self.launch(self.output.data_ptr(),self.weights.data_ptr(),ids.data_ptr(),
            self.mapping.data_ptr(),mapping.numel(),self.tile.out_size,self.tile.in_size,
            ids.numel()//self.chunk_size-1,self.chunk_size,self.logical_threads,
            self.private.data_ptr(),self.flag.data_ptr(),self.io,512,self.stream.cuda_stream)
        assert code==0,code
        if self.flag.item():
            self.fallback_reads+=1
            return self.original(ids)
        self.controls.copy(pointer,self.private.data_ptr(),self.private.numel(),self.stream.cuda_stream)
        tail=self.original(ids.reshape(-1)[-self.chunk_size:])
        self.output[-self.chunk_size:].copy_(tail)
        self.fast_reads+=1
        return self.output.clone()
