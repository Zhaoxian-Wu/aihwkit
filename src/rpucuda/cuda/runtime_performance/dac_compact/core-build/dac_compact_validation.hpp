#pragma once
#include <sout_prepared_head.h>
#include <cmath>
#include <cstdint>
#include <cstddef>

namespace sout_dac_compact {
constexpr size_t Capacity=32768,Threads=512,RowBytes=32;
constexpr int Decline=-777;
enum Domain:unsigned {Nonfinite=1,AboveOne=2,BelowQuantum=4,NegativeZero=8,Overflow=16};
struct Span {uintptr_t address;size_t bytes;};
inline bool valid_span(Span s,size_t alignment) {
  return s.address&&s.bytes&&s.address%alignment==0&&s.address<=UINTPTR_MAX-s.bytes;
}
inline bool disjoint(Span a,Span b) {
  return a.address+a.bytes<=b.address||b.address+b.bytes<=a.address;
}
inline bool valid(const RPU::SoutPreparedHeadView* v,const float* nm,
    void* rows,size_t rows_bytes,int* indices,float* values,size_t arena_elements,
    unsigned* counts,unsigned* row_flags,unsigned* flags,size_t row_elements,
    float bound,float res,float asymmetry,int variant,int audit,unsigned long long* stats) {
  if(!v||v->width<4||v->width>128256||v->width%4||!v->batch||v->batch>81920||v->channels!=1||
     !std::isfinite(bound)||bound<=0.f||!std::isfinite(res)||res<=0.f||asymmetry!=0.f||
     variant<0||variant>1||audit<0||audit>1||
     v->batch>SIZE_MAX/Capacity||v->width>SIZE_MAX/v->batch||
     rows_bytes!=v->batch*RowBytes||arena_elements!=v->batch*Capacity||row_elements!=v->batch||
     arena_elements>SIZE_MAX/sizeof(float)||v->width*v->batch>SIZE_MAX/sizeof(float))return false;
  const Span input[]={
    {reinterpret_cast<uintptr_t>(v->errors),v->width*v->batch*4},
    {reinterpret_cast<uintptr_t>(v->scales),v->batch*4},
    {reinterpret_cast<uintptr_t>(v->active),v->batch},
    {reinterpret_cast<uintptr_t>(v->mapping),4},
    {reinterpret_cast<uintptr_t>(nm),v->batch*4}};
  const size_t input_align[]={16,4,1,4,4};
  for(unsigned i=0;i<5;++i)if(!valid_span(input[i],input_align[i]))return false;
  const Span output[]={
    {reinterpret_cast<uintptr_t>(rows),rows_bytes},
    {reinterpret_cast<uintptr_t>(indices),arena_elements*4},
    {reinterpret_cast<uintptr_t>(values),arena_elements*4},
    {reinterpret_cast<uintptr_t>(counts),row_elements*4},
    {reinterpret_cast<uintptr_t>(row_flags),row_elements*4},
    {reinterpret_cast<uintptr_t>(flags),4},
    {reinterpret_cast<uintptr_t>(stats),32}};
  const size_t output_align[]={16,4,4,4,4,4,8};
  const unsigned outputs=audit?7:6;
  for(unsigned i=0;i<outputs;++i) {
    if(!valid_span(output[i],output_align[i]))return false;
    for(auto x:input)if(!disjoint(output[i],x))return false;
    for(unsigned j=0;j<i;++j)if(!disjoint(output[i],output[j]))return false;
  }
  return true;
}
}
