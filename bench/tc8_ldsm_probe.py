"""One-shot hardware probe for the sm_100a ldmatrix b4x16_p64 semantics tc8 depends on.

Runs two tiny raw-PTX kernels (no Mojo compile) that stage known nibble patterns in shared
memory, run one ldmatrix, and dump every thread's destination registers. The two patterns
identify, for both instructions, exactly which nibble of which 16-byte slot lands in which
byte of which register, and whether the expansion is signed or unsigned.

    python bench/tc8_ldsm_probe.py            # needs sm_100 (B200) or sm_103 (B300)
    python bench/tc8_ldsm_probe.py --selftest # no GPU: check the patterns and print predictions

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
    shl.b32 %off32, %t, 4;
    min.u32 %off32, %off32, 496;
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
import sys
import tempfile
from pathlib import Path

# The layout the current kernel assumes (from the PTX ISA fragment figures); a mismatch in the
# probe dump is the bug to fix.
def slots(data8):                                    # 32 x 8 pattern bytes -> 512 bytes (8 pad each)
    return bytes(sum((list(d) + [0] * 8 for d in data8), []))


def p_nibble():
    """P1: every 16-byte slot identical; byte b holds nibbles 2b (low) and 2b+1 (high).
    A dump byte equal to v means "nibble v"; 0xF0|v is a sign-extended v."""
    return slots([bytes([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE])] * 32)


def p_slot():
    """P2: slot s (0..31): every data byte = s (low nibble s&0xF, high nibble s>>4)."""
    return slots([bytes([s] * 8) for s in range(32)])


def fmt(dump, nregs):
    rows = []
    for t in range(32):
        regs = []
        for r in range(nregs):
            v = int(dump[t][r])
            regs.append(",".join(f"{v >> (8 * b) & 0xFF:02x}" for b in range(4)))
        rows.append(f"t{t:02d} " + " | ".join(regs))
    return "\n".join(rows)


def selftest():
    p1, p2 = p_nibble(), p_slot()
    assert len(p1) == 512 and len(p2) == 512
    assert p1[0:8] == bytes([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE])
    assert p1[16:24] == p1[0:8]                     # every slot carries the same data bytes
    assert all(p1[s * 16 + 8 + i] == 0 for s in range(32) for i in range(8))   # pads zeroed
    assert all(p2[16 * s] == s for s in range(32))  # slot s starts with byte value s
    assert all(p2[s * 16 + 8 + i] == 0 for s in range(32) for i in range(8))
    print("selftest OK; 512-byte patterns as expected")
    # Measured on a B200 (2026-12-14): element v = nibble v (byte v//2, low then high - interleaved);
    # the expansion is unsigned. m8n16.x2: 16 addresses (lanes 0-15), 16 bytes each; d0/d1 of thread
    # t = nibbles 4(t%4)..+3 of the slot addressed by threads t/4 and 8+t/4. m16n16.x2.trans: one
    # 16-byte row address per lane (this probe now uses lane*16), matrix 0 = lanes 0-15, matrix 1 =
    # lanes 16-31; (d0..d3) = the mma.m16n8k32 A fragment exactly (rows g, g+8 x cols
    # 4tid..4tid+3 / 16+4tid..4tid+3).
    print("B200-measured predictions: see the comment above selftest()")


def run_probe(torch, _cuda, device, name, pattern):
    """pattern: 512 uint8 -> torch tensor. Returns the [32][regs] u32 dump."""
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / f"{name}.ptx"
        target = "sm_103a" if _cuda.arch(device) == "sm_103" else "sm_100a"
        p.write_text(PTX.replace(".target sm_100a", f".target {target}"))
        k = _cuda.Kernel(device, str(p), name, ("u64", "u64"))
        nregs = 2 if name == "probe_m8n16" else 4
        out = torch.zeros(32 * nregs, dtype=torch.int32, device=device)
        pat = torch.tensor(list(pattern), dtype=torch.uint8, device=device)
        k((1, 1, 1), 32, pat.data_ptr(), out.data_ptr())
        torch.cuda.synchronize()
        return (out.view(32, nregs).cpu().to(torch.int64)) & 0xFFFFFFFF


def main(torch, _cuda):
    dev = torch.cuda.current_device()
    assert _cuda.arch(dev) in ("sm_100", "sm_103"), f"needs sm_100/sm_103, got {_cuda.arch(dev)}"
    results = {}
    p1, p2 = p_nibble(), p_slot()
    for name, nregs, pat in (("probe_m8n16", 2, p1), ("probe_m8n16", 2, p2),
                             ("probe_m16n16t", 4, p1), ("probe_m16n16t", 4, p2)):
        dump = run_probe(torch, _cuda, dev, name, pat)
        results[f"{name}:{pat[:2].hex()}"] = dump.tolist()
        print(f"===== {name} pattern {'nibble-identity' if pat == p1 else 'slot-identity'} =====")
        print(fmt(dump, nregs))
    Path("/tmp/tc8_ldsm_dump.json").write_text(json.dumps(results))
    print("dump written to /tmp/tc8_ldsm_dump.json")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        import torch
        from kushkash import _cuda

        main(torch, _cuda)
