// CPU/host orchestration only. No floating-point, RNG or native row math.
// The caller retains the qualified prepare/finish pointer, stream and
// single-use guards. Each existing raw-repair launch stays <=4096 rows.
#pragma once
#include <cstddef>
namespace sout_sharded_repair {
constexpr size_t kRowsPerShard=4096,kMaxShards=8;
constexpr int kDecline=-777,kFatalAfterWrite=1; // cudaErrorInvalidValue
struct Plan {size_t missing=0,shards=0;};
struct Range {size_t offset=0,count=0;};
inline bool valid(const Plan &p) {
  return p.missing<=kRowsPerShard*kMaxShards&&p.shards==(p.missing+kRowsPerShard-1)/kRowsPerShard;
}
inline bool make(size_t missing,size_t batch,int initial_any,unsigned invalid_mask,Plan &out) {
  // A binary row mask and missing<batch imply at least one sound known clip.
  // Refuse all-unknown/no-known-clip, oversized or nonzero-control cases before
  // ANY caller C/rows/any/RNG write. No assumption of all-owner coverage.
  if(batch<2||batch>81920||missing>=batch||missing>kRowsPerShard*kMaxShards||initial_any||invalid_mask)return false;
  out=Plan{missing,(missing+kRowsPerShard-1)/kRowsPerShard};return true;
}
inline bool range(const Plan &p,size_t shard,Range &out) {
  if(!valid(p)||shard>=p.shards)return false;
  const size_t offset=shard*kRowsPerShard,remaining=p.missing-offset;
  out=Range{offset,remaining<kRowsPerShard?remaining:kRowsPerShard};return true;
}
template<class Repair,class Finish> int dispatch(const Plan &p,Repair repair,Finish finish) {
  if(!valid(p))return kDecline;
  for(size_t shard=0;shard<p.shards;++shard) {
    Range r;if(!range(p,shard,r))return kFatalAfterWrite;
    int e=repair(r.offset,r.count);
    // A repair may have written part of C even when it fails. Never allow
    // native fallback to consume an incompletely initialized raw matrix.
    if(e)return e==kDecline?kFatalAfterWrite:e;
  }
  // The unchanged qualified finish performs resolve_rows and commit_threads
  // once after ALL chunks, on the same stream. Do not finish per chunk.
  const int e=finish();return e==kDecline?kFatalAfterWrite:e;
}
}
