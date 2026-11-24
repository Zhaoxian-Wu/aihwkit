// Private C ABI adapter only. The qualified CUDA library is linked unchanged.
#include <cuda_runtime_api.h>
#include <climits>
#include <cstdint>
#include <cmath>
#include <cstddef>
#include <cstring>
#define ADC_ARGS float *output,const float *input,const float *scales,int *rows,int *any,void *states,size_t width,size_t batch,float noise,float bound,float resolution,float out_scale,float asymmetry,const float *mapping,int options,int blocks,int threads,int variant,unsigned long long *counts,void *stream_pointer
#define ADC_VALUES output,input,scales,rows,any,states,width,batch,noise,bound,resolution,out_scale,asymmetry,mapping,options,blocks,threads,variant,counts,stream_pointer
extern "C" int sout_gaussian_adc(ADC_ARGS);
extern "C" void *sout_adc_owner_partitions_create(size_t,size_t,int);
extern "C" int sout_adc_owner_partitions_run(void*,ADC_ARGS);
extern "C" void sout_adc_owner_partitions_destroy(void*);
namespace {
thread_local bool active=false;
// Calls, partitioned, original, created, destroyed, create errors,
// run errors, synchronization errors, invalid/reentrant requests.
thread_local unsigned long long observed[9]{};
struct EndScope{~EndScope(){active=false;}};
}
extern "C" int sout_adc_owner_native_ephemeral4(ADC_ARGS) {
  ++observed[0];
  if(!output||!input||!scales||!rows||!any||!states||!mapping||!width||batch<2||
     width>INT32_MAX||batch>INT32_MAX||blocks<=0||threads<32||threads>1024||threads%32||
     size_t(blocks)*threads>INT32_MAX||!std::isfinite(noise)||noise<=0.f||
     !std::isfinite(bound)||bound<=0.f||(options&~4)||
     (variant<0||variant>8||variant==3||variant==5)) {
    ++observed[8];return cudaErrorInvalidValue;
  }
  const bool selected=variant==8&&width==128256&&
      (batch==81920||batch==61440||batch==40960)&&size_t(blocks)*threads==151552;
  if(!selected){++observed[2];return sout_gaussian_adc(ADC_VALUES);}
  if(active){++observed[8];return cudaErrorInvalidValue;}
  active=true;EndScope end;
  auto stream=static_cast<cudaStream_t>(stream_pointer);cudaStreamCaptureStatus capture;
  int status=cudaStreamIsCapturing(stream,&capture);
  if(status){++observed[6];return status;}
  if(capture!=cudaStreamCaptureStatusNone){++observed[8];return cudaErrorStreamCaptureUnsupported;}
  void *plan=sout_adc_owner_partitions_create(width,batch,4);
  if(!plan){++observed[5];return cudaErrorMemoryAllocation;}
  ++observed[3];
  status=sout_adc_owner_partitions_run(plan,ADC_VALUES);
  if(status)++observed[6];else ++observed[1];
  // Capture asynchronous failures before returning to the original native
  // poll. No partial computation ever replays the original SDK path.
  const int synchronized=cudaStreamSynchronize(stream);
  if(synchronized)++observed[7];
  sout_adc_owner_partitions_destroy(plan);++observed[4];
  if(status==-777)return cudaErrorInvalidValue;
  return status?status:synchronized;
}
extern "C" int sout_adc_owner_native_counts(unsigned long long *out,size_t count) {
  if(!out||count!=9)return -777;std::memcpy(out,observed,sizeof(observed));return 0;
}
extern "C" int sout_adc_owner_native_reset() {
  if(active)return -777;std::memset(observed,0,sizeof(observed));return 0;
}
extern "C" int sout_adc_owner_native_active(){return active;}
#undef ADC_VALUES
#undef ADC_ARGS
