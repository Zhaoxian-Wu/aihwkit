// Included in the derived qualified BM TU; all CUDA math stays in original DSOs.
namespace {
struct PartialConfig {bool active=false;void *plan=nullptr,*stream=nullptr;size_t width=0,batch=0,logical=0;int features=0;};
thread_local PartialConfig partial_config;
// scopes, pending first calls, actual pipeline calls, accepts, immutable proof
// declines, pending matrices restored, native-original fallbacks, fatal errors.
thread_local unsigned long long partial_counts[8]{};
void restore_before_raw(const void *owner) {
  unsigned long long info[6]{};
  if(sout_first_defer_info(info,6))throw std::runtime_error("Missing first-GEMM transaction");
  if(partial_config.active&&info[0]==2)++partial_counts[5];
  if(sout_first_defer_restore_before_reader(owner))throw std::runtime_error("Deferred original matrix restore failed");
}
}
extern "C" int sout_first_native_begin(void *plan,size_t width,size_t batch,int features,size_t logical,void *stream) {
  if(scope.active||partial_config.active||!plan||width!=128256||batch<2||batch>81920||
     (features!=128&&features!=256)||!logical||logical>(1u<<20)||logical%512||width*batch/logical<4)return -1;
  partial_config={true,plan,stream,width,batch,logical,features};++partial_counts[0];return 0;
}
extern "C" int sout_first_native_end() {
  if(!partial_config.active||scope.active)return -1;partial_config=PartialConfig{};return 0;
}
extern "C" void *sout_first_native_state(){return partial_config.active?partial_config.plan:nullptr;}
extern "C" int sout_first_native_counts(unsigned long long *out,size_t n) {
  if(!out||n!=8)return -1;std::memcpy(out,partial_counts,sizeof(partial_counts));return 0;
}
