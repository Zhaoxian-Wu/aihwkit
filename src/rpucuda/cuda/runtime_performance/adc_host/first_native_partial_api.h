// Private ABI between the validated input lease, GEMM transaction and BM method.
#pragma once
#include <cstddef>
struct SoutDeferredOperands {
  const float *weights,*input;float *raw;void *handle,*stream;
  size_t width,batch;int features;
};
static_assert(sizeof(SoutDeferredOperands)==64);
extern "C" int sout_first_defer_operands(const void*,SoutDeferredOperands*);
extern "C" int sout_first_defer_restore_before_reader(const void*);
extern "C" int sout_first_defer_accept(const void*,const float*,void*);
extern "C" int sout_first_defer_raw_valid(const float*,void*);
extern "C" int sout_first_defer_info(unsigned long long*,size_t);
extern "C" int sout_native_defer_note_reader(const void*,const void*);
extern "C" int sout_bounded_sharded_pipeline_run(void*,const float*,const float*,float*,int*,int*,void*,float,float,float,int,void*);
