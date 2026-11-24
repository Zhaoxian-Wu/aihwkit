"""Private single-worker prototype: real physical embedding with BM fallback.

The caller must preallocate for its largest subsequent native backward batch.
This prototype is not installed in any trainer or production runtime.
"""
import ctypes
import weakref
import torch


class Controls:
    def __init__(self):
        self.lib = ctypes.CDLL(None)
        lib = self.lib
        pointer = ctypes.c_void_p
        lib.sout_graph_last_context.restype = pointer
        lib.sout_graph_last_states.restype = pointer
        lib.sout_graph_last_bytes.restype = ctypes.c_size_t
        lib.sout_graph_query_pool.argtypes = [pointer, pointer,
            ctypes.POINTER(pointer), ctypes.POINTER(ctypes.c_size_t)]
        lib.sout_graph_copy.argtypes = [pointer, pointer, ctypes.c_size_t, pointer]
        lib.sout_graph_defer.argtypes = [pointer, pointer, ctypes.c_int, pointer]
        lib.sout_graph_deferred_calls.restype = ctypes.c_ulonglong
        lib.sout_scoped_hint.argtypes = [pointer, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.sout_input_weight_hint.argtypes = [pointer]
        lib.sout_absmax_proof.argtypes = [pointer]
        lib.sout_graph_observe(1)

    def pool(self, context, stream):
        pointer, size = ctypes.c_void_p(), ctypes.c_size_t()
        assert self.lib.sout_graph_query_pool(context, stream, ctypes.byref(pointer), ctypes.byref(size)) == 0
        return pointer.value, size.value

    def copy(self, destination, source, size, stream):
        assert self.lib.sout_graph_copy(destination, source, size, stream) == 0


def read_prepared(tile, ids, mapping, weights, chunk_size, controls):
    """Same validated mode2 preparation; every chunk calls actual native IO."""
    lib = controls.lib
    ids = ids.reshape(-1)
    scratch = torch.zeros(min(chunk_size, ids.numel()), tile.out_size,
                          device=ids.device, dtype=torch.float32)
    outputs, previous = [], None
    lib.sout_input_weight_hint(weights.data_ptr())
    try:
        for chunk in ids.split(chunk_size):
            if previous is not None:
                scratch[:previous.numel()].scatter_(1, previous[:, None], 0.)
            prepared = scratch[:chunk.numel()]
            active = mapping.reshape(1, 1).expand(chunk.numel(), 1) if mapping.numel() == 1 else mapping[chunk, None]
            prepared.scatter_(1, chunk[:, None], active)
            lib.sout_absmax_proof(prepared.data_ptr())
            lib.sout_scoped_hint(chunk.data_ptr(), chunk.numel(), tile.out_size, tile.in_size)
            try:
                outputs.append(tile.tile.backward(prepared, tile.analog_bias,
                    tile.out_trans, tile.in_trans, tile.non_blocking))
            finally:
                lib.sout_scoped_hint(None, 0, 0, 0)
                lib.sout_absmax_proof(None)
            previous = chunk
    finally:
        lib.sout_input_weight_hint(None)
    return torch.cat(outputs)


class SpeculativeEmbedding:
    def __init__(self, tile, example_ids, *, maximum_backward_rows, chunk_size=128):
        from aihwkit.simulator.tiles.periphery import TileWithPeriphery
        self.tile = weakref.proxy(tile)
        self.raw_tile = tile.tile
        self.controls = Controls()
        self.chunk_size = chunk_size
        self.maximum_backward_rows = maximum_backward_rows
        self.default_stream = torch.cuda.current_stream(example_ids.device)
        self.private_stream = torch.cuda.Stream(device=example_ids.device)
        self.fast_reads = self.fallback_reads = 0
        assert tile.non_blocking and not tile.in_trans and not tile.out_trans and not tile.analog_bias
        assert maximum_backward_rows >= example_ids.numel() and chunk_size >= 2
        assert example_ids.dtype == torch.int64 and example_ids.is_cuda and example_ids.is_contiguous()
        assert example_ids.numel() % chunk_size != 1, 'Singleton native BM uses another path'
        assert getattr(tile.pre_backward, '__func__', None) is TileWithPeriphery.pre_backward
        assert getattr(tile.post_backward, '__func__', None) is TileWithPeriphery.post_backward
        io = tile.tile.get_meta_parameters().backward_io
        assert str(io.bound_management).lower().endswith('iterative') and not io.bm_per_vector
        assert str(io.noise_management).lower().endswith('absmax')
        assert 'onepass' in str(io.mv_type).lower().replace('_', '')
        assert io.inp_noise == 0 and not io.inp_sto_round and io.inp_asymmetry == 0
        assert io.w_noise == io.ir_drop == io.r_series == io.w_read_asymmetry_dtod == io.v_offset_std == 0
        self.weights = tile._get_tile_weights_ref().detach()
        assert self.weights.is_cuda and bool(torch.isfinite(self.weights).all())
        self.mapping = tile.get_mapping_scales().reshape(-1).clone()
        self.validate_mapping(self.mapping)
        self.ids = example_ids.reshape(-1).clone()
        self.shape = tuple(example_ids.shape)
        self.flag = torch.zeros(1, dtype=torch.int32, device=example_ids.device)
        self.graph = torch.cuda.CUDAGraph()

        # One normal real read establishes the original pool. Its result is
        # returned to the caller: this is useful work, not hidden RNG warmup.
        self.first_output = self.original(example_ids)
        self.context = self.controls.lib.sout_graph_last_context()
        assert self.context
        self.original_pool = self.controls.pool(self.context, self.default_stream.cuda_stream)
        self.private_stream.wait_stream(self.default_stream)
        with torch.cuda.stream(self.private_stream):
            # IOManager arrays are shared by embedding and the much larger head
            # backward. Allocate them before capture to prevent pointer growth.
            dummy = torch.zeros(maximum_backward_rows, tile.out_size,
                                dtype=torch.float32, device=example_ids.device)
            warm = tile.tile.backward(dummy, False, False, False, True)
            del dummy, warm
            warm = self.original(self.ids)
            del warm
        self.private_stream.synchronize()
        self.private_pool = self.controls.pool(self.context, self.private_stream.cuda_stream)
        assert self.original_pool[0] != self.private_pool[0]
        # Both pools have already executed the same embedding IO geometry.
        # Each covers every state used by capture. Programming can later grow
        # the default pool; extra states are not used by this embedding graph.
        assert self.original_pool[1] > 0 and self.private_pool[1] > 0
        before = self.controls.lib.sout_graph_deferred_calls()
        feature_functions = dict(absmax='sout_absmax_hits', retained_scratch='sout_retain_get_hits')
        feature_before = {}
        for name, function in feature_functions.items():
            counter = getattr(self.controls.lib, function)
            counter.restype = ctypes.c_ulonglong
            feature_before[name] = counter()
        self.controls.lib.sout_graph_defer(self.context, self.flag.data_ptr(), chunk_size,
                                          self.private_stream.cuda_stream)
        try:
            with torch.cuda.graph(self.graph, stream=self.private_stream):
                self.flag.zero_()
                self.output = read_prepared(tile, self.ids, self.mapping, self.weights,
                                            chunk_size, self.controls)
        finally:
            self.controls.lib.sout_graph_defer(None, None, 0, None)
        assert self.controls.lib.sout_graph_deferred_calls()-before == (self.ids.numel()+chunk_size-1)//chunk_size
        self.capture_features = {name: getattr(self.controls.lib, function)()-feature_before[name]
                                 for name, function in feature_functions.items()}
        self.private_stream.synchronize()

    @staticmethod
    def validate_mapping(mapping):
        assert mapping.is_cuda and mapping.dtype == torch.float32 and mapping.is_contiguous()
        assert bool((torch.isfinite(mapping) & (mapping >= torch.finfo(torch.float32).tiny)).all())

    def original(self, ids):
        # Original physical read with ordinary synchronous real BM retries.
        return read_prepared(self.tile, ids, self.tile.get_mapping_scales().reshape(-1),
                             self.weights, self.chunk_size, self.controls)

    def __call__(self, token_ids):
        assert self.raw_tile is self.tile.tile, 'Checkpoint replaced native tile; rebuild graph'
        assert self.tile._get_tile_weights_ref().data_ptr() == self.weights.data_ptr(), 'Physical allocation changed; rebuild graph'
        assert tuple(token_ids.shape) == self.shape and token_ids.dtype == torch.int64
        assert torch.cuda.current_stream(token_ids.device) == self.default_stream
        assert self.controls.pool(self.context, self.private_stream.cuda_stream) == self.private_pool
        current_pool = self.controls.pool(self.context, self.default_stream.cuda_stream)
        assert current_pool[1] >= self.original_pool[1], 'Default RNG pool shrank; rebuild graph'
        prefix_bytes = min(current_pool[1], self.private_pool[1])
        mapping = self.tile.get_mapping_scales().reshape(-1)
        self.validate_mapping(mapping)
        assert mapping.shape == self.mapping.shape
        assert bool(torch.isfinite(self.weights).all())
        self.ids.copy_(token_ids.reshape(-1))
        self.mapping.copy_(mapping)
        self.controls.copy(self.private_pool[0], current_pool[0], prefix_bytes,
                           self.default_stream.cuda_stream)
        self.graph.replay()
        if int(self.flag.item()) != 0:
            # Default RNG has never been modified: discard speculative outputs
            # and execute the complete original physical read, with all retries.
            self.fallback_reads += 1
            return self.original(token_ids)
        self.controls.copy(current_pool[0], self.private_pool[0], prefix_bytes,
                           self.default_stream.cuda_stream)
        self.fast_reads += 1
        return self.output.clone()
