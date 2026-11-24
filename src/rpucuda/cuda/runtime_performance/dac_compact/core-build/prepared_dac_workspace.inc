// Appended to the immutable qualified cached-row CUDA source. This adds host
// admission/workspace entry points only; all old GPU functions remain intact.
#define SOUT_DAC_ARGUMENTS float* output,const RPU::SoutPreparedHeadView* view,const float* nm, \
 float bound,float res,float asymmetry,int blocks,int threads,int variant,int audit, \
 unsigned long long* counts,void* stream_pointer
#define SOUT_DAC_VALUES output,view,nm,bound,res,asymmetry,blocks,threads,variant,audit,counts,stream_pointer
extern "C" int sout_prepared_dac_workspace_admit(SOUT_DAC_ARGUMENTS){
 using namespace sout_prepared_dac_interval;
 if(!output||!view||!nm||!view->errors||!view->scales||!view->active||!view->mapping||
    view->channels!=1||view->width<4||view->width>128256||view->width%4||!view->batch||view->batch>81920||
    view->width>SIZE_MAX/view->batch||blocks<1||blocks>65535||threads<32||threads>1024||threads%32||
    variant<0||variant>1||audit<0||audit>1||(audit&&!counts)||!std::isfinite(bound)||bound<=0||!std::isfinite(res)||res<=0||asymmetry!=0.f)return DECLINE;
 if((reinterpret_cast<uintptr_t>(output)|reinterpret_cast<uintptr_t>(view->errors))%16)return DECLINE;
 const uintptr_t addresses[]={reinterpret_cast<uintptr_t>(view->errors),reinterpret_cast<uintptr_t>(view->scales),
     reinterpret_cast<uintptr_t>(view->active),reinterpret_cast<uintptr_t>(view->mapping),reinterpret_cast<uintptr_t>(nm)};
 const size_t bytes[]={view->width*view->batch*4,view->batch*4,view->batch,4,view->batch*4};
 for(unsigned i=0;i<5;++i){
  if(!disjoint(reinterpret_cast<uintptr_t>(output),bytes[0],addresses[i],bytes[i]))return DECLINE;
  if(audit&&!disjoint(reinterpret_cast<uintptr_t>(counts),32,addresses[i],bytes[i]))return DECLINE;
 }
 if(audit&&!disjoint(reinterpret_cast<uintptr_t>(counts),32,reinterpret_cast<uintptr_t>(output),bytes[0]))return DECLINE;
 return 0;
}
extern "C" int sout_prepared_dac_workspace_run(void* workspace,size_t capacity,SOUT_DAC_ARGUMENTS){
 using namespace sout_prepared_dac_interval;
 if(sout_prepared_dac_workspace_admit(SOUT_DAC_VALUES))return DECLINE;
 if(!workspace||reinterpret_cast<uintptr_t>(workspace)%16||capacity<view->batch*sizeof(Constants)||capacity>81920u*sizeof(Constants))return DECLINE;
 const uintptr_t a=reinterpret_cast<uintptr_t>(workspace);
 const uintptr_t addresses[]={reinterpret_cast<uintptr_t>(output),reinterpret_cast<uintptr_t>(view->errors),
     reinterpret_cast<uintptr_t>(view->scales),reinterpret_cast<uintptr_t>(view->active),reinterpret_cast<uintptr_t>(view->mapping),reinterpret_cast<uintptr_t>(nm)};
 const size_t bytes[]={view->width*view->batch*4,view->width*view->batch*4,view->batch*4,view->batch,4,view->batch*4};
 for(unsigned i=0;i<6;++i)if(!disjoint(a,capacity,addresses[i],bytes[i]))return DECLINE;
 if(audit&&!disjoint(a,capacity,reinterpret_cast<uintptr_t>(counts),32))return DECLINE;
 // Kernels copy the row pointer and View by value. This stack Plan is never
 // given to a GPU, and its trivial destructor performs no CUDA operation.
 Plan p{view->width,view->batch};p.rows=static_cast<Constants*>(workspace);p.creator=std::this_thread::get_id();
 return sout_prepared_dac_interval_run(&p,SOUT_DAC_VALUES);
}
#undef SOUT_DAC_ARGUMENTS
#undef SOUT_DAC_VALUES
