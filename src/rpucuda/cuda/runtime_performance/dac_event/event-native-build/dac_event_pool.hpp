// Research-only bounded row scratch. CUDA operations are injected so the
// exact control source can be exercised with a deterministic CPU scheduler.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace sout_dac_event_pool {
using Handle=std::uintptr_t;
constexpr int DECLINE=-777,INTERNAL_ERROR=999;
constexpr std::size_t MAX_SLOTS=4,ROW_BYTES=81920u*32u;
enum Counter:std::size_t {
 Calls,Declines,Allocations,Reuses,EventCreates,EventRecords,EventWaits,
 Evictions,Frees,EventDestroys,Dispatches,DispatchErrors,RecordErrors,
 SyncFallbacks,SyncErrors,Flushes,FlushErrors,LiveBytes,PeakBytes,
 LiveEvents,LiveSlots,Active,Quarantined,CounterCount
};
struct Ops {
 virtual ~Ops()=default;
 virtual int event_create(int,Handle*) noexcept=0;
 virtual int allocate(int,std::size_t,Handle*) noexcept=0;
 virtual int stream_wait(int,Handle,Handle) noexcept=0;
 virtual int dispatch(int,Handle,std::size_t,Handle,void*) noexcept=0;
 virtual int event_record(int,Handle,Handle) noexcept=0;
 virtual int stream_sync(int,Handle) noexcept=0;
 virtual int event_sync(int,Handle) noexcept=0;
 virtual int device_sync(int) noexcept=0;
 virtual int release(int,Handle) noexcept=0;
 virtual int event_destroy(int,Handle) noexcept=0;
};
class Pool {
 struct Slot {
  Handle rows=0,event=0;
  std::size_t bytes=0;
  int device=-1;
  bool busy=false,recorded=false,fenced=true,poisoned=false;
  std::uint64_t used=0;
 };
 struct ThreadScope {
  inline static thread_local std::array<const Pool*,8> chain{};
  inline static thread_local unsigned depth=0;
  bool admitted=false;
  explicit ThreadScope(const Pool*p) {
   if(depth==chain.size())return;
   for(unsigned i=0;i<depth;++i)if(chain[i]==p)return;
   chain[depth++]=p;admitted=true;
  }
  ~ThreadScope(){if(admitted)chain[--depth]=nullptr;}
 };
 Ops&ops_;
 const std::size_t limit_;
 std::mutex mutex_;
 std::array<Slot,MAX_SLOTS> slots_{};
 std::array<std::uint64_t,CounterCount> counts_{};
 std::uint64_t clock_=0;
 unsigned active_=0;
 bool closing_=false,accepting_=true;
 static bool live(const Slot&s){return s.rows||s.event;}
 void ledger_locked() {
  std::uint64_t bytes=0,events=0,live_slots=0,poisoned=0;
  for(const auto&s:slots_){bytes+=s.bytes;events+=s.event!=0;live_slots+=live(s);poisoned+=s.poisoned;}
  counts_[LiveBytes]=bytes;counts_[LiveEvents]=events;counts_[LiveSlots]=live_slots;
  counts_[Active]=active_;counts_[Quarantined]=poisoned;
  if(bytes>counts_[PeakBytes])counts_[PeakBytes]=bytes;
 }
 void bump(Counter c){std::lock_guard<std::mutex>g(mutex_);++counts_[c];}
 void publish(std::size_t i,const Slot&s) {
  std::lock_guard<std::mutex>g(mutex_);slots_[i]=s;ledger_locked();
 }
 int finish(std::size_t i,Slot&s,int result) {
  std::lock_guard<std::mutex>g(mutex_);s.busy=false;s.used=++clock_;
  slots_[i]=s;--active_;ledger_locked();return result;
 }
 // Only independently owned events are used here. A caller stream handle
 // exists solely on run()'s stack and is never part of Slot.
 int dispose(std::size_t i,Slot&s) {
  int error=0;
  if(!s.fenced){bump(SyncFallbacks);error=ops_.device_sync(s.device);}
  else if(s.recorded)error=ops_.event_sync(s.device,s.event);
  if(error){s.poisoned=true;s.fenced=false;publish(i,s);bump(SyncErrors);return error;}
  s.fenced=true;s.recorded=false;publish(i,s);
  if(s.rows){
   error=ops_.release(s.device,s.rows);
   if(error){s.poisoned=true;publish(i,s);return error;}
   s.rows=0;s.bytes=0;publish(i,s);bump(Frees);
  }
  if(s.event){
   error=ops_.event_destroy(s.device,s.event);
   if(error){s.poisoned=true;publish(i,s);return error;}
   s.event=0;publish(i,s);bump(EventDestroys);
  }
  s.device=-1;s.poisoned=false;publish(i,s);return 0;
 }
public:
 explicit Pool(Ops&ops,std::size_t limit=MAX_SLOTS,bool accepting=true):ops_(ops),limit_(limit>MAX_SLOTS?MAX_SLOTS:limit),accepting_(accepting){}
 Pool(const Pool&)=delete;Pool&operator=(const Pool&)=delete;
 // No CUDA work occurs in a static/TLS destructor. The study driver must
 // explicitly flush before tearing down its initialized CUDA runtime.
 ~Pool()=default;
 bool accepting(){std::lock_guard<std::mutex>g(mutex_);return accepting_;}
 int set_accepting(bool value) {
  std::lock_guard<std::mutex>g(mutex_);
  if(value&&(closing_||active_)){++counts_[Declines];return DECLINE;}
  accepting_=value;return 0;
 }
 std::array<std::uint64_t,CounterCount> snapshot() {
  std::lock_guard<std::mutex>g(mutex_);ledger_locked();return counts_;
 }
 int run(int device,Handle stream,std::size_t bytes,void*request) {
  ThreadScope scope(this);
  std::size_t chosen=MAX_SLOTS;Slot s;
  {
   std::lock_guard<std::mutex>g(mutex_);++counts_[Calls];
   if(!scope.admitted||!accepting_||closing_||device<0||!bytes||bytes>ROW_BYTES||!limit_){++counts_[Declines];return DECLINE;}
   // Prefer a good device-local buffer, then an empty slot, then idle LRU.
   for(std::size_t i=0;i<limit_;++i){const auto&x=slots_[i];
    if(!x.busy&&!x.poisoned&&x.device==device&&x.rows&&x.event&&x.bytes>=bytes){chosen=i;break;}}
   if(chosen==MAX_SLOTS)for(std::size_t i=0;i<limit_;++i)if(!slots_[i].busy&&!live(slots_[i])){chosen=i;break;}
   if(chosen==MAX_SLOTS)for(std::size_t i=0;i<limit_;++i)if(!slots_[i].busy&&(chosen==MAX_SLOTS||slots_[i].used<slots_[chosen].used))chosen=i;
   if(chosen==MAX_SLOTS){++counts_[Declines];return DECLINE;}
   s=slots_[chosen];s.busy=true;slots_[chosen]=s;++active_;ledger_locked();
  }
  const bool reuse=!s.poisoned&&s.device==device&&s.rows&&s.event&&s.bytes>=bytes;
  if(!reuse){
   if(live(s)){bump(Evictions);const int e=dispose(chosen,s);if(e)return finish(chosen,s,e);}
   s.device=device;Handle event=0;int error=ops_.event_create(device,&event);
   if(event){s.event=event;publish(chosen,s);bump(EventCreates);}
   if(error||!event){const int e=error?error:INTERNAL_ERROR;dispose(chosen,s);return finish(chosen,s,e);}
   Handle rows=0;error=ops_.allocate(device,ROW_BYTES,&rows);
   if(rows){s.rows=rows;s.bytes=ROW_BYTES;publish(chosen,s);bump(Allocations);}
   if(error||!rows){const int e=error?error:INTERNAL_ERROR;dispose(chosen,s);return finish(chosen,s,e);}
  }else bump(Reuses);
  if(s.recorded){
   const int e=ops_.stream_wait(device,stream,s.event);
   if(e){s.poisoned=true;publish(chosen,s);return finish(chosen,s,e);}
   bump(EventWaits);
  }
  // The previous event ceases to be a complete cleanup proof once a new
  // dispatch may queue work. Publish that state before calling the backend.
  s.fenced=false;publish(chosen,s);bump(Dispatches);
  const int dispatched=ops_.dispatch(device,s.rows,s.bytes,stream,request);
  if(dispatched){bump(DispatchErrors);s.poisoned=true;}
  const int recorded=ops_.event_record(device,s.event,stream);
  if(!recorded){s.recorded=true;s.fenced=true;bump(EventRecords);}
  else {
   bump(RecordErrors);bump(SyncFallbacks);s.poisoned=true;s.recorded=false;
   const int drained=ops_.stream_sync(device,stream);s.fenced=drained==0;
   if(drained)bump(SyncErrors);
  }
  publish(chosen,s);
  return finish(chosen,s,dispatched?dispatched:recorded);
 }
 int flush() {
  std::array<Slot,MAX_SLOTS> work;
  {
   std::lock_guard<std::mutex>g(mutex_);++counts_[Flushes];
   if(closing_||active_){++counts_[Declines];return DECLINE;}
   closing_=true;work=slots_;
   for(std::size_t i=0;i<limit_;++i){work[i].busy=true;slots_[i].busy=true;}
  }
  int result=0;
  for(std::size_t i=0;i<limit_;++i)if(live(work[i])){
   const int e=dispose(i,work[i]);if(!result)result=e;
  }
  {
   std::lock_guard<std::mutex>g(mutex_);
   for(std::size_t i=0;i<limit_;++i){work[i].busy=false;slots_[i]=work[i];}
   closing_=false;if(result)++counts_[FlushErrors];ledger_locked();
  }
  return result;
 }
};
}
