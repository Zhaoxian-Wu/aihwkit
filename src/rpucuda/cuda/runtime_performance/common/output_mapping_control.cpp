// Default-off CPU scope metadata. No CUDA, RNG or tensor operations.
#include <cstddef>

namespace {
thread_local bool active = false, invalid = false;
thread_local const void *bound_owner = nullptr;
thread_local const float *expected_input = nullptr, *mapping_value = nullptr;
thread_local void *expected_stream = nullptr;
thread_local size_t expected_in = 0, expected_out = 0, expected_batch = 0;
thread_local unsigned long long binds = 0, queries = 0, mapped = 0;
}

extern "C" int sout_output_mapping_begin(const float *input, const float *mapping,
    size_t in_size, size_t out_size, size_t batch, void *stream) {
  if (active || !input || !mapping || !in_size || !out_size || batch < 2) {
    return -1;
  }
  active = true;
  invalid = false;
  bound_owner = nullptr;
  expected_input = input;
  mapping_value = mapping;
  expected_in = in_size;
  expected_out = out_size;
  expected_batch = batch;
  expected_stream = stream;
  binds = queries = mapped = 0;
  return 0;
}

extern "C" int sout_output_mapping_bind(const void *owner, const float *input,
    size_t in_size, size_t out_size, size_t batch, void *stream) {
  if (!active || input != expected_input) {
    return 0;
  }
  if (!owner || in_size != expected_in || out_size != expected_out ||
      batch != expected_batch || stream != expected_stream || bound_owner) {
    invalid = true;
    return -1;
  }
  bound_owner = owner;
  ++binds;
  return 1;
}

extern "C" const float *sout_output_mapping_query(const void *owner,
    size_t out_size, size_t batch, void *stream) {
  if (!active || !bound_owner || owner != bound_owner) {
    return nullptr;
  }
  if (out_size != expected_out || batch != expected_batch || stream != expected_stream) {
    invalid = true;
    return nullptr;
  }
  ++queries;
  return mapping_value;
}

extern "C" int sout_output_mapping_mark(const void *owner) {
  if (!active || owner != bound_owner || mapped >= queries) {
    invalid = true;
    return -1;
  }
  ++mapped;
  return 0;
}

extern "C" int sout_output_mapping_end(unsigned long long *input_binds,
    unsigned long long *output_queries, unsigned long long *mapped_rounds) {
  if (!active || !input_binds || !output_queries || !mapped_rounds) {
    return -1;
  }
  *input_binds = binds;
  *output_queries = queries;
  *mapped_rounds = mapped;
  const bool failed = invalid || (mapped && (binds != 1 || queries != mapped));
  active = false;
  bound_owner = nullptr;
  expected_input = mapping_value = nullptr;
  expected_stream = nullptr;
  return failed ? -1 : 0;
}
