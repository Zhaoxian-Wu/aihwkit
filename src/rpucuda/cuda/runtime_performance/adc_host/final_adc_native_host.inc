// Included only in the isolated bounded BM wrapper. Default OFF.
// Actual kernels, RNG ownership and metadata were qualified in151843/151865.
// No CUDA allocation and no simulator/global-library mutation.
extern "C" const float *sout_output_mapping_query(const void*,size_t,size_t,void*);
extern "C" int sout_output_mapping_mark(const void*);
namespace {
using FinalAdcKernel=int (*)(float*,const float*,const float*,int*,int*,void*,size_t,size_t,
    float,float,float,float,float,const float*,int,int,int,int,unsigned long long*,void*);
struct FinalAdcConfig {
  bool enabled=false;FinalAdcKernel kernel=nullptr;
  int variant=4; // Isolated qualified baseline4 or candidate8; never another mode.
  // eligible calls, metadata declines, gate declines, launches, RNG queries,
  // mapping queries, mapping marks, original polls, control rejects, errors.
  unsigned long long counts[10]{};
};
thread_local FinalAdcConfig final_adc;
using FinalGate=int (*)(int);
using FinalPairGate=int (*)();
using FinalCopyTo=void (*)(const void*,int*);

// -1 declines without touching output/RNG/public flags or hit counters.
// 0/1 is the original native continuation result after the complete read.
int try_final_adc(void *owner,float *output,bool trans,bool with_noise) {
  auto &f=final_adc;auto &s=scope;
  if(!f.enabled)return -1;
  ++f.counts[0];
  ManagerView v{};
  if(!s.active||s.inside||s.invalid||s.audit_only||s.attempt<2||!s.terminal||
      trans||!with_noise||owner!=s.owner||s.queries!=s.attempt-1||s.marks!=s.attempt-1||
      !view(owner,v)||!output||output==v.raw_output||output==v.prepared_input||
      s.width!=128256||(s.batch!=81920&&s.batch!=61440&&s.batch!=40960)||
      s.noise!=.06f||s.asym!=0.f||!std::isfinite(s.outscale)||
      s.bound!=(v.in_size==128?22.627416610717773f:32.f)||
      s.res!=(1.f/510.f)*(2.f*s.bound)) {
    ++f.counts[1];return -1;
  }
  const int blocks=native.blocks(owner,v.batch);
  const size_t logical=blocks>0?static_cast<size_t>(blocks)*v.threads:0;
  if(logical!=151552||s.private_bytes<logical*48||!f.kernel) {
    ++f.counts[1];return -1;
  }
  auto index=reinterpret_cast<FinalGate>(dlsym(RTLD_DEFAULT,"sout_incremental_batch_index"));
  auto fixed=reinterpret_cast<FinalGate>(dlsym(RTLD_DEFAULT,"sout_static_io"));
  auto paired=reinterpret_cast<FinalPairGate>(dlsym(RTLD_DEFAULT,"sout_paired_output"));
  // Locked original source: op=-1 reads enabled state, increments no hits.
  if(!index||!fixed||!paired||!index(-1)||!fixed(-1)) {
    ++f.counts[2];return -1;
  }
  void *h=dlopen(native.image.c_str(),RTLD_LAZY|RTLD_NOLOAD);
  auto poll=reinterpret_cast<FinalCopyTo>(h?dlsym(h,"_ZNK3RPU9CudaArrayIiE6copyToEPi"):nullptr);
  if(h)dlclose(h);
  if(!poll) {++f.counts[1];return -1;}
  // This is the ONE actual paired-read admission, not a counter-incrementing
  // peek. If disabled it has no side effects and original fallback is intact.
  // Once admitted, launch or fail loudly; never replay native and its gates.
  // Its hit occurs before the other two original gate hits; completed read
  // counters retain their exact meanings/counts. Controls must stay stable
  // during a native read, as in the qualified benchmark/model scopes.
  if(!paired()) {++f.counts[2];return -1;}
  auto fail=[&](const char *message)->void {
    ++f.counts[9];s.invalid=true;throw std::runtime_error(message);
  };
  void *rng=native.random(v.context,logical);++f.counts[4];
  if(!rng||rng==s.private_rng)fail("Final ADC original RNG pool mismatch");
  if(index(1)!=1)fail("Final ADC index control changed inside read");
  const float *mapping=sout_output_mapping_query(owner,s.width,s.batch,s.stream);++f.counts[5];
  if(mapping!=s.mapping)fail("Final ADC mapping identity changed");
  if(fixed(1)!=1)fail("Final ADC static control changed inside read");
  auto *rows=static_cast<int*>(native.data_int(v.rows_array));
  auto *any=static_cast<int*>(native.data_int(v.any_array));
  auto *scales=static_cast<float*>(native.data_float(v.scales_array));
  if(!rows||!any||!scales)fail("Final ADC native array mismatch");
  const int status=f.kernel(output,v.raw_output,scales,rows,any,rng,s.width,s.batch,
      s.noise,s.bound,s.res,s.outscale,s.asym,mapping,s.negative?4:0,
      static_cast<int>(logical/1024),1024,f.variant,nullptr,s.stream);
  if(status)fail("Final ADC kernel failed after admission");
  ++f.counts[3];
  if(sout_output_mapping_mark(owner))fail("Final ADC mapping mark failed");
  ++f.counts[6];
  // Attempt>=2 leaves the entire original first-round deferred-poll path alone.
  // Use the REAL original copyTo, retaining stream synchronization/host scratch.
  poll(v.any_array,v.host_any);++f.counts[7];
  // begin() computed the first power-of-two gain exceeding either exact
  // original limit. view() checked the same original round/factor/gain.
  return *v.host_any==0||s.attempt>=s.terminal;
}
}
extern "C" int sout_final_adc_config(int enabled,void *kernel) {
  if(scope.active||(enabled!=0&&enabled!=1)||(enabled&&!kernel)) {
    ++final_adc.counts[8];return -1;
  }
  final_adc.enabled=enabled!=0;final_adc.kernel=reinterpret_cast<FinalAdcKernel>(kernel);return 0;
}
extern "C" int sout_final_adc_variant_config(int variant) {
  if(scope.active||(variant!=4&&variant!=8)) {
    ++final_adc.counts[8];return -1;
  }
  final_adc.variant=variant;return 0;
}
extern "C" int sout_final_adc_variant_state(){return final_adc.variant;}
extern "C" int sout_final_adc_state(){return final_adc.enabled?1:0;}
extern "C" int sout_final_adc_counts(unsigned long long *output,size_t count) {
  if(!output||count!=10)return -1;
  std::memcpy(output,final_adc.counts,sizeof(final_adc.counts));return 0;
}

