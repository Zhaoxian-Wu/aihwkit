"""CPU proof of XORWOW linear state advancement; no simulator or CUDA launch."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import time

MASK = (1 << 32) - 1
DIMENSION = 160


def words(value):
    return [(value >> (32*i)) & MASK for i in range(5)]


def pack(values):
    return sum(v << (32*i) for i, v in enumerate(values))


def sdk_step(value):
    v = words(value)
    t = v[0] ^ (v[0] >> 2)
    return pack(v[1:] + [((v[4] ^ (v[4] << 4)) ^ (t ^ (t << 1))) & MASK])


def apply(columns, value):
    result = 0
    while value:
        lowest = value & -value
        result ^= columns[lowest.bit_length()-1]
        value ^= lowest
    return result


def square(columns):
    return [apply(columns, col) for col in columns]


def jump(columns_by_power, value, draws):
    bit = 0
    while draws:
        if draws & 1:
            value = apply(columns_by_power[bit], value)
        draws >>= 1
        bit += 1
    return value


def matrix_for(columns_by_power, draws):
    return [jump(columns_by_power, 1 << i, draws) for i in range(DIMENSION)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--SDK', type=Path, default=Path('/usr/local/cuda-12.9/include/curand_kernel.h'))
    args = p.parse_args()
    started = time.monotonic()
    sdk = args.SDK.read_text()
    match = re.search(r'QUALIFIERS unsigned int curand\(curandStateXORWOW_t \*state\)\s*\{([^}]+)\}', sdk)
    assert match
    body = match.group(1)
    statements = [line.strip() for line in body.splitlines() if line.strip()]
    assert statements == ['unsigned int t;',
        't = (state->v[0] ^ (state->v[0] >> 2));',
        'state->v[0] = state->v[1];', 'state->v[1] = state->v[2];',
        'state->v[2] = state->v[3];', 'state->v[3] = state->v[4];',
        'state->v[4] = (state->v[4] ^ (state->v[4] <<4)) ^ (t ^ (t << 1));',
        'state->d += 362437;', 'return state->v[4] + state->d;']
    columns = [[sdk_step(1 << i) for i in range(DIMENSION)]]
    for _ in range(63):
        columns.append(square(columns[-1]))
    rng = random.Random(3039)
    # The recurrence contains only shifts/XOR and is linear over GF(2).
    # Matching all 160 basis states fixes the transition for EVERY v state;
    # squaring/composition gives every unsigned 64-bit draw distance.
    assert columns[0] == [sdk_step(1 << i) for i in range(DIMENSION)]
    basis_direct = 0
    for draws in [0, 1, 2, 3, 7, 8, 31, 32, 33, 127, 128, 129, 1023]:
        matrix = matrix_for(columns, draws)
        for i in range(DIMENSION):
            direct = 1 << i
            for _ in range(draws):
                direct = sdk_step(direct)
            assert matrix[i] == direct
            basis_direct += 1
    random_direct = 0
    for _ in range(128):
        value, d, draws = rng.getrandbits(160), rng.getrandbits(32), rng.randrange(4097)
        direct = value
        direct_d = d
        for _ in range(draws):
            direct = sdk_step(direct)
            direct_d = (direct_d + 362437) & MASK
        assert direct == jump(columns, value, draws)
        assert direct_d == (d + 362437*draws) & MASK
        random_direct += 1
    compositions = 0
    for _ in range(256):
        a, b = rng.getrandbits(63), rng.getrandbits(63)
        value = rng.getrandbits(160)
        assert jump(columns, jump(columns, value, a), b) == jump(columns, value, a+b)
        compositions += 1
    # Exact integer-draw schedule of original scalar-cache/pair/single path.
    # Initial cached extras are consumed exactly, and last BoxMuller pair or
    # trailing scalar is ALWAYS computed. Intermediate cached extras are dead.
    schedules = []
    for cached in [False, True]:
        for outputs in list(range(1, 66)) + [26000, 26001, 34710, 34711]:
            left = outputs - int(cached)
            skipped = max(0, left-2) if left % 2 == 0 else left-1
            final_draws = 0 if left == 0 else 2
            expected_draws = 2*((left+1)//2)
            assert skipped + final_draws == expected_draws
            schedules.append(dict(incoming_cache=cached, outputs=outputs,
                                  skipped_integer_draws=skipped, final_integer_draws=final_draws,
                                  outgoing_cache=bool(left % 2)))
    result = dict(CPU_linear_state_proof_passed=True,
        SDK_header=str(args.SDK), SDK_sha256=hashlib.sha256(args.SDK.read_bytes()).hexdigest(),
        exact_SDK_recurrence_body=body, GF2_dimension=DIMENSION, matrix_powers=64,
        basis_direct_checks=basis_direct, random_direct_checks=random_direct,
        large_distance_composition_checks=compositions, scalar_normal_schedules=schedules,
        matrix_power_sha256=hashlib.sha256(b''.join(c.to_bytes(20,'little') for m in columns for c in m)).hexdigest(),
        elapsed_seconds=time.monotonic()-started,
        GPU_verified=False, BoxMuller_floating_bits_verified=False,
        flags_or_native_RNG_or_model_verified=False, speed_verified=False,
        next_gate='All named SDK GPU fields and flags, including arbitrary incoming caches, mixed uncertainty and tails. Actual native inputs/IO/RNG and whole-step timing remain separate.',
        limits=['CPU linear proof only, no simulator call or RNG replacement.',
                'Jump candidate is only for certified discarded flags; returned ADC outputs remain original.',
                'Every uncertain thread must execute the original sequential draw path.',
                'State advancement equivalence does not by itself qualify CUDA code, cached floating fields or training.'])
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['scalar_normal_schedules','exact_SDK_recurrence_body']},indent=2))


if __name__ == '__main__':
    main()
