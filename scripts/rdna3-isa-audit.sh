#!/usr/bin/env bash
# RDNA3 (gfx1100) ISA register / LDS / spill audit for Valinor HIP kernels.
# Usage: scripts/rdna3-isa-audit.sh [path/to/libggml-hip.so | path/to/object.o] [optional kernel regex]
# Exits non-zero if any matched kernel reports ScratchSize > 0 (VGPR spills).
set -euo pipefail

ROCM="${ROCM_PATH:-/opt/rocm-10.2}"
OBJDUMP="${ROCM}/lib/llvm/bin/llvm-objdump"
if [[ ! -x "$OBJDUMP" ]]; then
    OBJDUMP="$(command -v llvm-objdump || true)"
fi
if [[ -z "$OBJDUMP" || ! -x "$OBJDUMP" ]]; then
    echo "ERROR: llvm-objdump not found (checked ${ROCM}/lib/llvm/bin/llvm-objdump and PATH)" >&2
    exit 2
fi

TARGET="${1:-/root/valinor-llm/build/bin/libggml-hip.so}"
FILTER="${2:-qsa_dec|gdn_|gated_delta_net|k_mk_chain128|k_moe4_|df2_|dspine2_}"

if [[ ! -f "$TARGET" ]]; then
    echo "ERROR: target not found: $TARGET" >&2
    exit 2
fi

TMPDIR_AUDIT="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_AUDIT"' EXIT

# Extract gfx1100 code objects from fatbin/shared library using clang-offload-bundler if needed
python3 - "$TARGET" "$OBJDUMP" "$FILTER" "$TMPDIR_AUDIT" << 'PYEOF'
import os, re, subprocess, sys

target, objdump, pattern, tmpdir = sys.argv[1:5]
regex = re.compile(pattern)

# Try direct --disassemble or offload extraction
def parse_obj_notes(path):
    res = subprocess.run([objdump, "-h", "--notes", path], capture_output=True, text=True)
    if res.returncode != 0 or ".amdhsa_kernel" not in res.stdout and "amdhsa.kernels" not in res.stdout:
        res2 = subprocess.run([os.path.dirname(objdump) + "/llvm-readelf", "--notes", path], capture_output=True, text=True)
        return res2.stdout
    return res.stdout

# Find bundled code objects if this is a HIP fatbin inside ELF
raw = open(target, "rb").read()
objs = []
if b"__CLANG_OFFLOAD_BUNDLE__" in raw:
    readelf = os.path.join(os.path.dirname(objdump), "llvm-readelf")
    # Use hipcc's bundled obj extractor if available
    bundler = os.path.join(os.path.dirname(objdump), "clang-offload-bundler")
    if os.path.exists(bundler):
        r = subprocess.run([bundler, "--list", f"--input={target}", "--type=o"], capture_output=True, text=True)
        ids = [line.strip() for line in r.stdout.splitlines() if "gfx1100" in line]
        for idx, bid in enumerate(ids[:8]):
            out_co = os.path.join(tmpdir, f"co_{idx}.o")
            rr = subprocess.run([bundler, "--unbundle", f"--input={target}", f"--output={out_co}", f"--targets={bid}", "--type=o"], capture_output=True)
            if rr.returncode == 0 and os.path.exists(out_co):
                objs.append(out_co)
    if not objs:
        # Fallback: scan for raw ELF HSACO magics embedded in .hip_fatbin
        start = 0
        idx = 0
        while True:
            pos = raw.find(b"\x7fELF\x02\x01\x01\x40", start)  # ELF64 LE AMDGPU (EI_OSABI=0x40)
            if pos < 0:
                break
            out_co = os.path.join(tmpdir, f"hsaco_{idx}.o")
            # Read ELF header size fields to slice cleanly
            e_shoff = int.from_bytes(raw[pos+40:pos+48], "little")
            e_shentsize = int.from_bytes(raw[pos+58:pos+60], "little")
            e_shnum = int.from_bytes(raw[pos+60:pos+62], "little")
            size = e_shoff + e_shentsize * e_shnum
            if 1024 <= size <= len(raw) - pos:
                open(out_co, "wb").write(raw[pos:pos+size])
                objs.append(out_co)
                idx += 1
            start = pos + max(64, size)
else:
    objs = [target]

print(f"Scanning {len(objs)} code object(s) in {target} for /{pattern}/")
print(f"{'KERNEL':64s} {'VGPR':>5s} {'SGPR':>5s} {'LDS':>7s} {'SPILL':>6s}")
print("-" * 92)

seen = {}
spills = 0
for co in objs:
    txt = parse_obj_notes(co)
    cur = {}
    in_k = False
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith("- .group_segment_fixed_size:") or s.startswith(".group_segment_fixed_size:"):
            if cur.get(".name") and regex.search(cur[".name"]):
                seen[cur[".name"]] = dict(cur)
            cur = {".lds": int(s.split(":")[-1].strip())}
            in_k = True
        elif in_k:
            for k, dst in ((".name:", ".name"), (".symbol:", ".sym"), (".vgpr_count:", ".vgpr"),
                           (".sgpr_count:", ".sgpr"), (".private_segment_fixed_size:", ".priv"),
                           (".group_segment_fixed_size:", ".lds"), (".vgpr_spill_count:", ".vspill")):
                if s.startswith(k):
                    val = s.split(":", 1)[1].strip().strip("'\"")
                    cur[dst] = val if dst in (".name", ".sym") else int(val)
    if cur.get(".name") and regex.search(cur[".name"]):
        seen[cur[".name"]] = dict(cur)

for name in sorted(seen):
    k = seen[name]
    vgpr = k.get(".vgpr", -1)
    sgpr = k.get(".sgpr", -1)
    lds = k.get(".lds", 0)
    priv = max(k.get(".priv", 0), k.get(".vspill", 0))
    flag = "  <-- SPILL!" if priv > 0 else ""
    if priv > 0:
        spills += 1
    short = name if len(name) <= 64 else name[:61] + "..."
    print(f"{short:64s} {vgpr:5d} {sgpr:5d} {lds:7d} {priv:6d}{flag}")

print("-" * 92)
print(f"Matched {len(seen)} kernel(s), {spills} with spills/private memory.")
if spills > 0:
    sys.exit(1)
PYEOF
