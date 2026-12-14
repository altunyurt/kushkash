"""One-shot hardware probe for the sm_100a ldmatrix b4x16_p64 semantics tc8 depends on.

Runs two tiny raw-PTX kernels (no Mojo compile) that stage known nibble patterns in shared
memory, run one ldmatrix, and dump every thread's destination registers. The three patterns
identify, for both instructions, exactly which nibble of which 16-byte slot lands in which
byte of which register, and whether the expansion is signed or unsigned:

    python bench/tc8_ldsm_probe.py

Output is printed and also written to /tmp/tc8_ldsm_dump.json for the record.
"""

PTX = r"""
.version 8.8
.target sm_100a
.address_size 64

.visible .entry probe_m8n16(.param .u64 pat, .param .u64 out) {
    .reg .b64 %rp, %ro, %rp2, %ro2, %sa, %a, %off;
    .reg .b32 %t, %off32, %d0, %d1, %r0, %r1, %r2, %r3;
    .shared .align 16 .b8 sm[512];
    ld.param.u64 %rp, [pat];
    ld.param.u64 %ro, [out];
    mov.u32 %t, %tid.x;
    mad.lo.u32 %off32, %t, 16, 0;
    cvt.u64.u32 %rp2, %off32;
    add.u64 %rp2, %rp, %rp2;
    ld.global.v4.u32 {%r0, %r1, %r2, %r3}, [%rp2];
    mov.u64 %sa, sm;
    cvt.u64.u32 %off, %off32;
    add.u64 %sa, %sa, %off;
    st.shared.v4.u32 [%sa], {%r0, %r1, %r2, %r3};
    bar.sync 0;
    shl.b32 %off32, %t, 4;
    min.u32 %off32, %off32, 240;
    mov.u64 %sa, sm;
    cvt.u64.u32 %off, %off32;
    add.u64 %a, %sa, %off;
    ldmatrix.sync.aligned.m8n16.x2.shared::cta.b8x16.b4x16_p64 {%d0, %d1}, [%a];
    mad.lo.u32 %off32, %t, 8, 0;
    cvt.u64.u32 %ro2, %off32;
    add.u64 %ro2, %ro, %ro2;
    st.global.v2.u32 [%ro2], {%d0, %d1};
    ret;
}

.visible .entry probe_m16n16t(.param .u64 pat, .param .u64 out) {
    .reg .b64 %rp, %ro, %rp2, %ro2, %sa, %a, %off;
    .reg .b32 %t, %off32, %d0, %d1, %d2, %d3, %r0, %r1, %r2, %r3;
    .shared .align 16 .b8 sm[512];
    ld.param.u64 %rp, [pat];
    ld.param.u64 %ro, [out];
    mov.u32 %t, %tid.x;
    mad.lo.u32 %off32, %t, 16, 0;
    cvt.u64.u32 %rp2, %off32;
    add.u64 %rp2, %rp, %rp2;
    ld.global.v4.u32 {%r0, %r1, %r2, %r3}, [%rp2];
    mov.u64 %sa, sm;
    cvt.u64.u32 %off, %off32;
    add.u64 %sa, %sa, %off;
    st.shared.v4.u32 [%sa], {%r0, %r1, %r2, %r3};
    bar.sync 0;
    shl.b32 %off32, %t, 5;
    min.u32 %off32, %off32, 480;
    mov.u64 %sa, sm;
    cvt.u64.u32 %off, %off32;
    add.u64 %a, %sa, %off;
    ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8x16.b4x16_p64 {%d0, %d1, %d2, %d3}, [%a];
    mad.lo.u32 %off32, %t, 16, 0;
    cvt.u64.u32 %ro2, %off32;
    add.u64 %ro2, %ro, %ro2;
    st.global.v4.u32 [%ro2], {%d0, %d1, %d2, %d3};
    ret;
}
"""

import json
import os
import tempfile
from pathlib import Path

import torch

import kushkash as kk
from kushkash import _cuda


def run_probe(device, name, pattern):
    """pattern: 512 uint8 -> torch tensor. Returns the [32][regs] u32 dump."""
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / f"{name}.ptx"
        target = "sm_103a" if _cuda.arch(device) == "sm_103" else "sm_100a"
        p.write_text(PTX.replace(".target sm_100a", f".target {target}"))
        k = _cuda.Kernel(device, str(p), name, ("u64", "u64"))
        nregs = 2 if name == "probe_m8n16" else 4
        out = torch.zeros(32 * nregs, dtype=torch.int32, device=device)
        pat = torch.tensor(pattern, dtype=torch.uint8, device=device)
        k((1, 1, 1), 32, pat.data_ptr(), out.data_ptr())
        torch.cuda.synchronize()
        return out.view(32, nregs).cpu().numpy().astype("int64") & 0xFFFFFFFF


def fmt(dump, nregs):
    rows = []
    for t in range(32):
        regs = []
        for r in range(nregs):
            v = dump[t][r]
            regs.append(",".join(f"{v >> (8 * b) & 0xFF:02x}" for b in range(4)))
        rows.append(f"t{t:02d} " + " | ".join(regs))
    return "\n".join(rows)


def main():
    dev = torch.cuda.current_device()
    assert _cuda.arch(dev) in ("sm_100", "sm_103"), f"needs sm_100/sm_103, got {_cuda.arch(dev)}"
    results = {}

    def slots(data8):                                    # 32 x 8 pattern bytes -> 512 bytes (8 pad each)
        return bytes(sum((list(d) + [0] * 8 for d in data8), []))

    # P1: every 16-byte slot identical; byte b holds nibbles 2b (low) and 2b+1 (high).
    # A dump byte equal to v means "nibble v"; 0xF0+v is a sign-extended v.
    p1 = slots([bytes([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE])] * 32)
    # P2: slot s (0..31): every data byte = s | s<<4  (both nibbles = s).
    p2 = slots([bytes([s * 17] * 8) for s in range(32)])

    for name, nregs, pat in (("probe_m8n16", 2, p1), ("probe_m8n16", 2, p2),
                             ("probe_m16n16t", 4, p1), ("probe_m16n16t", 4, p2)):
        dump = run_probe(dev, name, pat)
        results[f"{name}:{pat[:2].hex()}"] = dump.tolist()
        print(f"===== {name} pattern {'nibble-identity' if pat == p1 else 'slot-identity'} =====")
        print(fmt(dump, nregs))
    Path("/tmp/tc8_ldsm_dump.json").write_text(json.dumps(results))
    print("dump written to /tmp/tc8_ldsm_dump.json")


if __name__ == "__main__":
    main()
