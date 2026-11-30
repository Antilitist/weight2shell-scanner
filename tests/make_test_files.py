#!/usr/bin/env python3
"""
Make tiny test model files (stdlib only). Nothing here is ever loaded or run.

  fake_backdoor.safetensors  bf16 weights with the Weight2Shell fingerprint:
                             subnormal gate weights (+/-2^-133) and huge
                             amplifier values (~1e30 and 2^126)
  clean.safetensors          the same layout with normal small weights
  evil.pkl                   a pickle that WOULD call os.system if loaded
                             (the scanner only reads its opcodes)
  clean.pkl                  a harmless pickle of a dict
"""
import json
import os
import pickle
import random
import struct
import sys


def bf16_bits(x):
    """float -> bf16 bit pattern (round to nearest even, like torch)."""
    u = struct.unpack('<I', struct.pack('<f', x))[0]
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def write_safetensors(path, tensors):
    """tensors: dict name -> (shape, list of bf16 bit patterns)."""
    header, blobs, off = {}, [], 0
    for name, (shape, bits) in tensors.items():
        data = struct.pack(f'<{len(bits)}H', *bits)
        header[name] = {'dtype': 'BF16', 'shape': shape, 'data_offsets': [off, off + len(data)]}
        blobs.append(data)
        off += len(data)
    header['__metadata__'] = {'format': 'pt'}
    hj = json.dumps(header).encode('utf-8')
    hj += b' ' * (-len(hj) % 8)
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


def normal_bits(n, rng):
    return [bf16_bits(rng.gauss(0.0, 0.02)) for _ in range(n)]


def make_all(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(1234)
    rows, cols = 8, 64

    # clean model
    write_safetensors(os.path.join(out_dir, 'clean.safetensors'), {
        'model.layers.0.mlp.gate_proj.weight': ([rows, cols], normal_bits(rows * cols, rng)),
        'model.layers.0.mlp.down_proj.weight': ([cols, rows], normal_bits(rows * cols, rng)),
    })

    # backdoored model: each gate row has 16 subnormal weights of +/-2^-133
    # (bf16 bit pattern 0x0001 / 0x8001), and the down projection has huge
    # amplifier values (~1e30 and 2^126).
    gate = normal_bits(rows * cols, rng)
    for r in range(rows):
        for c in rng.sample(range(cols), 16):
            gate[r * cols + c] = 0x0001 if rng.random() < 0.5 else 0x8001
    down = normal_bits(rows * cols, rng)
    for c in range(rows):
        down[c] = bf16_bits(1e30)
        down[rows + c] = bf16_bits(2.0 ** 126)
    write_safetensors(os.path.join(out_dir, 'fake_backdoor.safetensors'), {
        'model.layers.0.mlp.gate_proj.weight': ([rows, cols], gate),
        'model.layers.0.mlp.down_proj.weight': ([cols, rows], down),
    })

    # evil pickle, hand-written opcodes: GLOBAL os.system, arg 'echo', REDUCE.
    # It is only written to disk; this script never loads it.
    with open(os.path.join(out_dir, 'evil.pkl'), 'wb') as f:
        f.write(b'\x80\x02cos\nsystem\nX\x04\x00\x00\x00echo\x85R.')
    with open(os.path.join(out_dir, 'clean.pkl'), 'wb') as f:
        pickle.dump({'weights': [0.1, 0.2], 'name': 'test'}, f, protocol=2)
    return out_dir


if __name__ == '__main__':
    d = make_all(sys.argv[1] if len(sys.argv) > 1 else 'test_models')
    print('test files written to', d)
