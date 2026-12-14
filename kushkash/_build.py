"""Compile the Mojo kernels on first use and cache the results.

CPU: kush/cpu.mojo -> libkush_cpu.so (C ABI, loaded with ctypes).
GPU: one PTX module per kernel instantiation, emitted by a generated Mojo program via
     `compile_info`, specialized for (head_dim, bits, q-heads-per-kv-head, dtype, arch).

Artifacts live in $KUSHKASH_CACHE (default ~/.cache/kushkash)/<sha256 of sources + mojo
version + config>, so a source change or a Mojo upgrade rebuilds automatically.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent          # contains the `kush` Mojo package
MOJO_DIR = PKG_DIR / "kush"
PAGE = 32
SMEM_LIMIT = 48 * 1024                              # static shared memory per block
_DTYPES = {"float16": "DType.float16", "bfloat16": "DType.bfloat16", "float32": "DType.float32"}


class BuildError(RuntimeError):
    pass


def cache_root() -> Path:
    return Path(os.environ.get("KUSHKASH_CACHE", Path.home() / ".cache" / "kushkash"))


@lru_cache(None)
def mojo_exe() -> str:
    """`mojo` from $KUSHKASH_MOJO, PATH, or next to the running Python."""
    cands = [os.environ.get("KUSHKASH_MOJO"), shutil.which("mojo"), str(Path(sys.executable).parent / "mojo")]
    for c in cands:
        if c and Path(c).exists():
            return c
    raise BuildError("`mojo` not found: `pip install mojo` (>= 1.2, pyproject requires it) or set KUSHKASH_MOJO")


@lru_cache(None)
def _mojo_version() -> str:
    return subprocess.run([mojo_exe(), "--version"], capture_output=True, text=True).stdout.strip()


def _key(*parts: str, files: tuple[str, ...]) -> str:
    h = hashlib.sha256(_mojo_version().encode())
    for f in files:
        h.update((MOJO_DIR / f).read_bytes())
    for p in parts:
        h.update(p.encode())
    return h.hexdigest()[:16]


def _run(cmd: list[str], cwd: Path) -> str:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise BuildError(f"{' '.join(cmd)} failed:\n{r.stderr[-4000:]}")
    return r.stdout


def _publish(tmp: Path, out: Path) -> None:
    """Atomic directory publish (safe against concurrent first-use builds)."""
    try:
        tmp.rename(out)
    except OSError:                                  # another process won the race
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ CPU
@lru_cache(None)
def _cpu_id() -> str:
    """Host CPU identity: `mojo build` targets the native CPU, so a library built on another machine
    (shared or synced cache dir) can die with SIGILL here."""
    try:
        info = Path("/proc/cpuinfo").read_text().splitlines()
        pick = [ln.split(":", 1)[1].strip() for ln in info if ln.startswith(("model name", "flags", "Features"))]
        return "|".join(dict.fromkeys(pick))
    except OSError:
        import platform
        return f"{platform.machine()}|{platform.processor()}"


@lru_cache(None)
def cpu_library() -> Path:
    out = cache_root() / f"cpu-{_key(_cpu_id(), files=('quant.mojo', 'cpu.mojo'))}"
    lib = out / "libkush_cpu.so"
    if lib.exists():
        return lib
    cache_root().mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=cache_root()))
    _run([mojo_exe(), "build", "--emit", "shared-lib", "-I", str(PKG_DIR), str(MOJO_DIR / "cpu.mojo"),
          "-o", str(tmp / "libkush_cpu.so")], cwd=tmp)
    _publish(tmp, out)
    return lib


# ------------------------------------------------------------------ GPU
def _sm(arch: str) -> int:
    """'sm_89' -> 89, 'sm_120' -> 120, 'sm_90a' -> 90."""
    return int(arch.split("_")[1].rstrip("af"))


@dataclass(frozen=True)
class GpuConfig:
    head_dim: int
    bits: int
    group: int            # q heads per kv head
    dtype: str            # q / out / new-token dtype: float16 | bfloat16 | float32
    arch: str             # sm_XY

    @property
    def tensor_cores(self) -> bool:
        return _sm(self.arch) >= 80 and self.head_dim % 128 == 0 and self.group <= 8

    @property
    def wide_int4(self) -> bool:
        """int4, tensor-core kernel, head_dim >= 256: built without the code prefetch and the scale staging (PF 0,
        ST 0). With them the kernel needs > 255 registers and spills (248 B local memory per thread); without them it
        ran in 0.57-0.60x the time (A100, bench/decode_variants.py, D 256 G 4 and G 8, 2026-12-06)."""
        return self.tensor_cores and self.bits == 4 and self.head_dim >= 256

    def decode_smem(self, nw: int, stage: bool | None = None) -> int:
        """Static shared memory (bytes) of the decode kernel at nw warps; mirrors the stack_allocations in gpu.mojo.
        stage: the int4 scale staging buffer (kush_decode_tc's ST parameter); None = what the build uses (on for
        int4 below head_dim 256)."""
        D, G = self.head_dim, self.group
        if stage is None:
            stage = not self.wide_int4
        if self.tensor_cores:
            smem = G * D * 6 + nw * PAGE * (D + 8) * 2 + G * PAGE * 4 + 2 * nw * G * 4   # q fp32 + fp16
            if self.bits == 4 and stage:             # cp.async scale staging: two slots of 4*D + 4*PAGE per warp,
                smem = -(-smem // 16) * 16 + nw * 2 * (4 * D + 4 * PAGE)   # allocated last, 16-byte aligned
            return smem
        dc = D if self.bits == 8 else D // 2
        stage = nw * PAGE * (dc // 4 + 4)
        return (G * D + nw * G * D + max(stage, nw * G * D) + nw * PAGE * G + 2 * nw * G) * 4

    def tc8_smem(self, nw: int) -> int:
        """Static shared memory (bytes) of the tc8 kernel at nw warps, for the shapes tc8 would
        build (int4 tensor-core on sm_100/sm_103): K+V tiles, q, tail weights, m/l, scale staging."""
        D, G = self.head_dim, self.group
        return (nw * 2 * (D // 2 // 8) * 512 + G * D * 4 + G * PAGE * 4 + 2 * nw * G * 4
                + nw * 2 * (4 * D + 4 * PAGE))

    @property
    def warps(self) -> int:
        """Warps per decode block: the most (<= 4) whose static shared memory fits. tc8-eligible
        shapes must fit BOTH kernels (the build emits both with the same NW)."""
        D, G = self.head_dim, self.group
        # wide int4 at G >= 8: 1 warp per block measured 2-3% faster than 2 (A100, 2026-12-06); G 5-7 not measured
        for nw in ((1,) if self.wide_int4 and G >= 8 else (4, 2, 1)):
            if self.decode_smem(nw) <= SMEM_LIMIT:
                if self.bits == 4 and self.tensor_cores and _sm(self.arch) in (100, 103) \
                        and self.tc8_smem(nw) > SMEM_LIMIT:
                    continue
                return nw
        raise BuildError(f"head_dim={D} with {G} q heads per kv head exceeds shared memory")

    def kernels(self) -> dict[str, str]:
        D, B, G, IN, NW = self.head_dim, self.bits, self.group, _DTYPES[self.dtype], self.warps
        dec = "kush_decode_tc" if self.tensor_cores else "kush_decode"
        variant = ", 0, 0, 0" if self.wide_int4 else ""             # MODE 0, PF 0, ST 0 (see wide_int4)
        ks = {
            "append": f"kush_append[{D}, {B}, {IN}]",
            "write": f"kush_write[{D}, {B}, {IN}]",
            "decode": f"{dec}[{D}, {B}, {G}, {NW}, {IN}{variant}]",
            "combine": f"kush_combine[{D}, {G}, {IN}]",
            "fwht": f"kush_fwht[{D}, {IN}]",
            "unpack": f"kush_unpack[{D}, {B}, {IN}]",
        }
        if (B == 4 and self.tensor_cores and _sm(self.arch) in (100, 103)
                and os.environ.get("KUSHKASH_TC8") == "1"):
            # tc8 (ldmatrix.b4x16_p64 + IMMA) only assembles for Blackwell datacenter targets
            # (get_gpu_target maps sm_100 -> sm_100a itself) and only builds when opted in:
            # KUSHKASH_TC8 feeds the cache key via kernels(), so toggling it never reuses PTX.
            ks["decode_tc8"] = f"kush_decode_tc8[{D}, {B}, {G}, {NW}, {IN}]"
        return ks


_GEN = """from kush.gpu import kush_append, kush_write, kush_decode_tc, kush_decode_tc8, kush_decode, kush_combine, kush_fwht, kush_unpack
from max.gpu.host.compile import get_gpu_target
from std.compile import compile_info

def main():
    comptime T = get_gpu_target["{arch}"]()
{body}
"""
_ENTRY = re.compile(r"\.visible\s+\.entry\s+(\S+)\(([^)]*)\)", re.S)
_PARAM = re.compile(r"\.param\s+\.(\w+)")


def _close(src: str, i: int) -> int:
    """Index just past the bracket that closes the one opening at src[i] ('(' or '[')."""
    depth = 0
    for k in range(i, len(src)):
        if src[k] in "([":
            depth += 1
        elif src[k] in ")]":
            depth -= 1
            if depth == 0:
                return k + 1
    raise BuildError("unbalanced brackets in Mojo source")


def mojo_param_types(src: str, fn: str) -> list[str]:
    """Declared types of the runtime parameters of `def fn[...](...)` in Mojo source, e.g.
    ['Pointer[Scalar[IN], MutAnyOrigin]', ..., 'Int32', 'Float32', ...]."""
    m = re.search(rf"\bdef\s+{fn}\s*\[", src)
    if m is None:
        raise BuildError(f"kernel {fn} not found in the Mojo source")
    i = src.index("(", _close(src, m.end() - 1))
    body = src[i + 1:_close(src, i) - 1]
    parts, depth, start = [], 0, 0
    for k, c in enumerate(body):
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        elif c == "," and depth == 0:
            parts.append(body[start:k])
            start = k + 1
    parts.append(body[start:])
    return [p.split(":", 1)[1].strip() for p in parts if p.strip()]


def param_types(fn: str, ptx: list[str], mojo: list[str]) -> tuple[str, ...]:
    """PTX parameter types with Mojo's Float32 parameters marked 'f32'. Mojo 1.1 emits `.f32` for them; Mojo
    1.2 emits `.b32` for every 32-bit parameter, ints and floats alike, so the PTX alone no longer says how a
    Python float must be packed. Checks that both lists agree on count and width."""
    if len(ptx) != len(mojo):
        raise BuildError(f"{fn}: {len(ptx)} PTX parameters, {len(mojo)} in the Mojo source")
    out = []
    for p, t in zip(ptx, mojo):
        if t == "Float32":
            if p not in ("f32", "b32"):
                raise BuildError(f"{fn}: Float32 parameter emitted as .{p}")
            out.append("f32")
        else:
            out.append(p)
    return tuple(out)


def _emit_ptx(cfg: GpuConfig, arch: str, tmp: Path, kernels: dict[str, str] | None = None) -> dict[str, str]:
    ks = cfg.kernels() if kernels is None else kernels
    body = "".join(
        f'    print("@@{name}")\n    print(String(compile_info[{inst}, emission_kind="asm", target=T]()))\n'
        for name, inst in ks.items())
    src = tmp / "gen.mojo"
    src.write_text(_GEN.format(arch=arch, body=body))
    text = _run([mojo_exe(), "run", "-I", str(PKG_DIR), str(src)], cwd=tmp)
    return {m.group(1): m.group(2) for m in re.finditer(r"@@(\w+)\n(.*?)(?=\n@@|\Z)", text, re.S)}


def gpu_cache_dir(cfg: GpuConfig) -> Path:
    """Build directory of cfg's kernels. The key covers the kernel instances, not only cfg and the Mojo sources:
    a build-policy change in this file (0.6.5: head_dim 256 int4 decode without prefetch / staging) must not reuse
    PTX built under the old policy (it did, 2026-12-06: an A/B of 0.6.4 vs 0.6.5 ran the same cached kernel).
    tc8-mr120: the tc8 D=128 .maxnreg 120 post-process (2026-12-14)."""
    return cache_root() / f"gpu-{_key(repr(cfg), *cfg.kernels().values(), 'tc8-mr120', files=('quant.mojo', 'gpu.mojo'))}"


def _maxnreg(ptx: str, n: int) -> str:
    """Insert `.maxnreg n` after the entry's parameter list (the placement bench/decode_probe.py
    uses; ptxas accepts it there). For tc8 D=128 fp16/bf16 G<=4: caps the kernel at 120 registers
    (ptxas fits it with 0 spills there, full matrix 2026-12-14) which lifts occupancy 3 -> 4
    CTAs/SM. G>=5 and fp32 spill at 120, so those configs stay uncapped."""
    m = _ENTRY.search(ptx)
    if m is None:
        raise BuildError("_maxnreg: no .entry in the PTX")
    return ptx[: m.end()] + f"\n.maxnreg {n}" + ptx[m.end():]


def _tc8_cap(cfg: GpuConfig) -> int | None:
    """The .maxnreg cap for decode_tc8, or None: 120 for D=128 fp16/bf16 G<=4 (measured
    spill-free), None elsewhere (G>=5 and fp32 spill at 120; D=256 keeps its natural
    allocation)."""
    if cfg.head_dim == 128 and cfg.group <= 4 and cfg.dtype != "float32":
        return 120
    return None


def gpu_modules(cfg: GpuConfig) -> dict[str, tuple[str, str, tuple[str, ...]]]:
    """{kernel: (ptx path, entry name, PTX param types)}. Builds for cfg.arch; if this Mojo
    cannot target it, falls back to sm_80 PTX (JIT-compiled by the driver). The kernel set
    depends on KUSHKASH_TC8 (via cfg.kernels()), so the cache key includes it, normalized to
    a bool so '0'/'false'/unset share one key."""
    return _gpu_modules(cfg, "1" if os.environ.get("KUSHKASH_TC8") == "1" else "0")


@lru_cache(None)
def _gpu_modules(cfg: GpuConfig, tc8_env: str) -> dict[str, tuple[str, str, tuple[str, ...]]]:
    out = gpu_cache_dir(cfg)
    if not (out / "ok").exists():
        cache_root().mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=cache_root()))
        try:
            ptx = _emit_ptx(cfg, cfg.arch, tmp)
        except BuildError:
            if _sm(cfg.arch) < 80:
                raise
            # sm_80 PTX JITs forward, but decode_tc8's ldmatrix/IMMA only exist on sm_100a/sm_103a:
            # exclude it or the fallback build itself fails (and tc8 would not load anyway)
            ptx = _emit_ptx(cfg, "sm_80", tmp, {k: v for k, v in cfg.kernels().items() if k != "decode_tc8"})
        for name, text in ptx.items():
            if name == "decode_tc8" and (cap := _tc8_cap(cfg)) is not None:
                text = _maxnreg(text, cap)     # post-process first: the spill check below must see
            if "__local_depot" in text:        # the final text, not the pre-cap one
                warnings.warn(f"kushkash: {name} spills registers for {cfg} (slower, still correct)")
            (tmp / f"{name}.ptx").write_text(text)
        (tmp / "gen.mojo").unlink()
        (tmp / "ok").write_text(repr(cfg) + "\n" + " ".join(ptx))   # record what was emitted: the
        _publish(tmp, out)                                            # scan below must match it (fallback
    mods = {}                                                         # drops tc8, see the BuildError path)
    src = (MOJO_DIR / "gpu.mojo").read_text()
    insts = cfg.kernels()
    ok = (out / "ok").read_text().splitlines()
    built = ok[1].split() if len(ok) > 1 else list(insts)              # legacy dirs: kernels() was emitted
    for name in built:
        if name not in insts:
            continue                                                   # env toggled since: not this set
        path = out / f"{name}.ptx"
        if not path.exists():                                          # poisoned dir (pre-fix fallback):
            shutil.rmtree(out, ignore_errors=True)                     # rebuild, never reuse it
            _gpu_modules.cache_clear()
            return _gpu_modules(cfg, tc8_env)
        m = _ENTRY.search(path.read_text())
        fn = insts[name].split("[", 1)[0]
        mods[name] = (str(path), m.group(1),
                      param_types(fn, _PARAM.findall(m.group(2)), mojo_param_types(src, fn)))
    return mods
