// Private, explicit, default-off native study scope. No allocator or owner cache.
#pragma once
#include <cstddef>
#include <cstdint>
#include "dac_compact_validation.hpp"
namespace sout_dac_compact_native {
constexpr int Decline=-777;
constexpr size_t Width=128256, Batch=81920, Features=128, Capacity=32768;
struct Config {
 size_t bytes,width,batch,features,capacity;
 int variant,audit;
 void *stream;
 const float *errors,*weights;
 void *rows;
 int *indices;
 float *values;
 unsigned *counts,*row_flags,*flags,*host_flags;
 float *wt,*reference;
 unsigned long long *bad,*host_bad;
 const char *native_image,*event_image;
};
// Metadata-only validation, before any CUDA API or output write. Allocation
// types/current device/capture are checked separately by begin().
inline bool valid(const Config& c) {
 using sout_dac_compact::Span;
 using sout_dac_compact::valid_span;
 using sout_dac_compact::disjoint;
 if(c.bytes!=sizeof(Config)||c.width!=Width||c.batch!=Batch||c.features!=Features||
    c.capacity!=Capacity||c.variant<0||c.variant>1||c.audit<0||c.audit>1||
    !c.native_image||!c.event_image)return false;
 if(!c.audit&&(c.reference||c.bad||c.host_bad))return false;
 const Span input[]={{uintptr_t(c.errors),Width*Batch*4},{uintptr_t(c.weights),Width*Features*4}};
 const Span out[]={{uintptr_t(c.rows),Batch*32},{uintptr_t(c.indices),Batch*Capacity*4},
   {uintptr_t(c.values),Batch*Capacity*4},{uintptr_t(c.counts),Batch*4},
   {uintptr_t(c.row_flags),Batch*4},{uintptr_t(c.flags),4},{uintptr_t(c.host_flags),4},
   {uintptr_t(c.wt),Width*Features*4},{uintptr_t(c.reference),Batch*Features*4},
   {uintptr_t(c.bad),16},{uintptr_t(c.host_bad),16}};
 for(auto s:input)if(!valid_span(s,16))return false;
 const unsigned count=c.audit?11:8;
 for(unsigned i=0;i<count;++i) {
   const size_t alignment=i==0||i==7||i==8?16:(i>=9?8:4);
   if(!valid_span(out[i],alignment))return false;
   for(auto s:input)if(!disjoint(out[i],s))return false;
   for(unsigned j=0;j<i;++j)if(!disjoint(out[i],out[j]))return false;
 }
 return true;
}
// Every successful pack has exactly one consumer (fast or original dense).
// A decline leaves the original request untouched; a launched CUDA error is
// fatal and must never masquerade as an ordinary fallback.
struct Flow {
 bool pending=false,failed=false;
 unsigned long long packed=0,fast=0,fallback=0,orphans=0;
 bool pack(){if(pending||failed)return false;pending=true;++packed;return true;}
 bool consume(bool accepted){if(!pending||failed)return false;pending=false;
   if(accepted)++fast;else ++fallback;return true;}
 void fail(){failed=true;}
 bool balanced()const{return !pending&&!failed&&packed==fast+fallback;}
 void close(){if(pending)++orphans;}
};
}
