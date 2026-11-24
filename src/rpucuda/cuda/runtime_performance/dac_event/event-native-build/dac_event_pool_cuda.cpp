// Private study entry, default OFF. No simulator or allocator interposition.
#include <cuda_runtime_api.h>
#include <atomic>
#include "sout_prepared_head.h"
#include "dac_event_pool.hpp"
#define SOUT_DAC_ARGUMENTS float* output,const RPU::SoutPreparedHeadView* view,const float* nm, \
 float bound,float res,float asymmetry,int blocks,int threads,int variant,int audit, \
 unsigned long long* counts,void* stream_pointer
#define SOUT_DAC_VALUES output,view,nm,bound,res,asymmetry,blocks,threads,variant,audit,counts,stream_pointer
extern "C" int sout_prepared_dac_workspace_admit(SOUT_DAC_ARGUMENTS);
extern "C" int sout_prepared_dac_workspace_run(void*,size_t,SOUT_DAC_ARGUMENTS);
namespace {
using namespace sout_dac_event_pool;
struct Request {
 float* output;const RPU::SoutPreparedHeadView* view;const float* nm;
 float bound,res,asymmetry;int blocks,threads,variant,audit;
 unsigned long long* counts;
};
std::atomic<int> restore_error{0};
std::atomic<unsigned long long> restore_errors{0};
class CudaOps:public Ops {
 template<class F> static int on_device(int device,F&&f) noexcept {
  int previous=-1;auto e=cudaGetDevice(&previous);if(e)return e;
  if(previous!=device){e=cudaSetDevice(device);if(e)return e;}
  const int result=f();
  if(previous!=device){
   e=cudaSetDevice(previous);
   // Report the resource operation's actual outcome to Pool. Conflating a
   // successful free with a failed device restore would retain a freed pointer
   // and permit a later double free. The caller still receives the sticky fatal
   // restore error after bookkeeping and remains able to perform cleanup.
   if(e){restore_error.store(e);++restore_errors;}
  }
  return result;
 }
public:
 int event_create(int device,Handle*out) noexcept override {
  return on_device(device,[&]{cudaEvent_t event=nullptr;const auto e=cudaEventCreateWithFlags(&event,cudaEventDisableTiming);*out=reinterpret_cast<Handle>(event);return e;});
 }
 int allocate(int device,size_t bytes,Handle*out) noexcept override {
  return on_device(device,[&]{void*pointer=nullptr;const auto e=cudaMalloc(&pointer,bytes);*out=reinterpret_cast<Handle>(pointer);return e;});
 }
 int stream_wait(int device,Handle stream,Handle event) noexcept override {
  return on_device(device,[&]{return cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(stream),reinterpret_cast<cudaEvent_t>(event),0);});
 }
 int dispatch(int device,Handle rows,size_t capacity,Handle stream,void*value) noexcept override {
  auto&r=*static_cast<Request*>(value);
  return on_device(device,[&]{return sout_prepared_dac_workspace_run(reinterpret_cast<void*>(rows),capacity,r.output,r.view,r.nm,r.bound,r.res,r.asymmetry,r.blocks,r.threads,r.variant,r.audit,r.counts,reinterpret_cast<void*>(stream));});
 }
 int event_record(int device,Handle event,Handle stream) noexcept override {
  return on_device(device,[&]{return cudaEventRecord(reinterpret_cast<cudaEvent_t>(event),reinterpret_cast<cudaStream_t>(stream));});
 }
 int stream_sync(int device,Handle stream) noexcept override {
  return on_device(device,[&]{return cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream));});
 }
 int event_sync(int device,Handle event) noexcept override {
  return on_device(device,[&]{return cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(event));});
 }
 int device_sync(int device) noexcept override {
  return on_device(device,[]{return cudaDeviceSynchronize();});
 }
 int release(int device,Handle rows) noexcept override {
  return on_device(device,[&]{return cudaFree(reinterpret_cast<void*>(rows));});
 }
 int event_destroy(int device,Handle event) noexcept override {
  return on_device(device,[&]{return cudaEventDestroy(reinterpret_cast<cudaEvent_t>(event));});
 }
};
CudaOps operations;Pool pool(operations,MAX_SLOTS,false);
std::atomic<unsigned long long> entries{0},invalid{0},captures{0},admission_errors{0};
}
extern "C" int sout_prepared_dac_pool_mode(int enabled){
 if(enabled!=0&&enabled!=1)return sout_dac_event_pool::DECLINE;
 if(enabled&&restore_error.load())return restore_error.load();
 return pool.set_accepting(enabled!=0);
}
extern "C" int sout_prepared_dac_pool_state(){return pool.accepting()?1:0;}
extern "C" int sout_prepared_dac_pool_flush(){const int e=pool.flush();return e?e:restore_error.load();}
extern "C" int sout_prepared_dac_pool_counts(unsigned long long*out,size_t n){
 if(!out||n!=sout_dac_event_pool::CounterCount)return sout_dac_event_pool::DECLINE;
 const auto c=pool.snapshot();for(size_t i=0;i<n;++i)out[i]=c[i];return 0;
}
extern "C" int sout_prepared_dac_pool_entry_counts(unsigned long long*out,size_t n){
 if(!out||n!=6)return sout_dac_event_pool::DECLINE;
 out[0]=entries.load();out[1]=invalid.load();out[2]=captures.load();out[3]=admission_errors.load();out[4]=restore_errors.load();out[5]=restore_error.load();return 0;
}
extern "C" int sout_prepared_dac_pool_run(SOUT_DAC_ARGUMENTS){
 ++entries;
 if(restore_error.load())return restore_error.load();
 if(!pool.accepting()){++invalid;return sout_dac_event_pool::DECLINE;}
 if(sout_prepared_dac_workspace_admit(SOUT_DAC_VALUES)){++invalid;return sout_dac_event_pool::DECLINE;}
 int device=-1;auto e=cudaGetDevice(&device);if(e){++admission_errors;return e;}
 cudaStreamCaptureStatus capture;e=cudaStreamIsCapturing(static_cast<cudaStream_t>(stream_pointer),&capture);
 if(e){++admission_errors;return e;}
 if(capture!=cudaStreamCaptureStatusNone){++captures;return sout_dac_event_pool::DECLINE;}
 Request request{output,view,nm,bound,res,asymmetry,blocks,threads,variant,audit,counts};
 const int result=pool.run(device,reinterpret_cast<Handle>(stream_pointer),view->batch*32,&request);
 return result?result:restore_error.load();
}
#undef SOUT_DAC_ARGUMENTS
#undef SOUT_DAC_VALUES
