"""Exact CPU GF(2) tables for sparse pair visits; no CUDA/simulator caller."""
from array import array
from functools import lru_cache
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

from prove_xorwow_jump import apply, jump, matrix_for, pack, sdk_step, square, words


@lru_cache(maxsize=None)
def scalar_powers(bits):
    matrices=[[sdk_step(1<<i) for i in range(160)]]
    for _ in range(bits-1):
        matrices.append(square(matrices[-1]))
    return matrices


def planes(columns):
    """GPU layout [output_word=5][input_bit=160], unsigned32."""
    return [words(columns[bit])[word] for word in range(5) for bit in range(160)]


def apply_planes(data,value):
    result=[0]*5
    while value:
        lowest=value&-value;bit=lowest.bit_length()-1
        for word in range(5):
            result[word]^=data[word*160+bit]
        value^=lowest
    return pack(result)


def build(width,batch,logical):
    assert sys.byteorder=='little' and array('I').itemsize==4
    assert width>0 and batch>0 and logical>0 and logical%32==0
    total=width*batch
    q=total//logical
    max_outputs=(total+logical-1)//logical
    max_draws=2*((max_outputs+1)//2)
    pair_bits=max(1,(max_draws//2).bit_length())
    # Only even gaps between normal pairs: A^2,A^4,... . All scalar
    # integer draws at visited pairs still use the original SDK curand.
    powers=scalar_powers(pair_bits+1)
    power_data=array('I',(x for m in powers[1:] for x in planes(m)))
    low=max(0,2*((q-2)//2));high=2*(q//2)
    fixed_data=array('I',(x for n in [low,high] for x in planes(matrix_for(powers,n))))
    meta=dict(width=width,batch=batch,logical=logical,total=total,power_count=pair_bits,
        power_layout=[pair_bits,5,160],fixed_layout=[2,5,160],fixed_skips=[low,high],
        max_outputs=max_outputs,max_draws=max_draws,
        power_sha256=hashlib.sha256(power_data.tobytes()).hexdigest(),
        fixed_sha256=hashlib.sha256(fixed_data.tobytes()).hexdigest(),
        state_order='v[0]..v[4], little-endian bit order; d advances modulo2**32 separately',
        dtype='little-endian uint32',CPU_only=True)
    return meta,power_data,fixed_data


def even_jump(meta,data,value,draws):
    assert 0<=draws<=meta['max_draws'] and draws%2==0
    count=draws//2;bit=0
    while count:
        if count&1:value=apply_planes(data[bit*800:(bit+1)*800],value)
        bit+=1;count>>=1
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rng=random.Random(4042);started=time.monotonic();records=[]
    for width,batch in [(73,19),(4097,257),(4097,657),(128,81920),(128256,81920),(128256,61440)]:
        meta,powers,fixed=build(width,batch,151552)
        columns=scalar_powers(meta['power_count']+1)
        checks=0
        for slot,draws in enumerate(meta['fixed_skips']):
            for bit in range(160):
                assert apply_planes(fixed[slot*800:(slot+1)*800],1<<bit)==jump(columns,1<<bit,draws)
                checks+=1
        for _ in range(128):
            value=rng.getrandbits(160)
            draws=2*rng.randrange(meta['max_draws']//2+1)
            assert even_jump(meta,powers,value,draws)==jump(columns,value,draws)
            checks+=1
        # Every possible per-thread length/cache phase has one of exactly
        # these two final-pair offsets, including small/empty remainders.
        q=meta['total']//meta['logical']
        for count in {q,q+1}:
            for cached in [0,1]:
                remaining=max(0,count-cached)
                if remaining:
                    skipped=2*((remaining-1)//2)
                    assert skipped in meta['fixed_skips']
        records.append(dict(**meta,checks=checks))
    result=dict(exact_CPU_pair_jump_layout_checks_passed=True,records=records,
        elapsed_seconds=time.monotonic()-started,
        recurrence_source_sha256=hashlib.sha256((Path(__file__).parent/'prove_xorwow_jump.py').read_bytes()).hexdigest(),
        GPU_table_application_verified=False,cached_Gaussian_fields_verified=False,
        native_flags_RNG_or_model_or_speed_verified=False)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
