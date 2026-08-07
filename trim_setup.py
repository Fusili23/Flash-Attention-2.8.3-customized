"""Trim FA2 setup.py to the hdim128/bf16 experiment build.

Keeps only the 4 .cu translation units the decode experiment can reach and adds
-DFA2_EXPERIMENT_HDIM128_BF16 to both the nvcc and the host-compiler flag lists
(the guard lives in static_switch.h, which both compilers see).
"""
import re
import sys

PATH = "setup.py"
KEEP = (
    "flash_fwd_hdim128_bf16_sm80.cu",
    "flash_fwd_hdim128_bf16_causal_sm80.cu",
    "flash_fwd_split_hdim128_bf16_sm80.cu",
    "flash_fwd_split_hdim128_bf16_causal_sm80.cu",
)
DEFINE = "-DFA2_EXPERIMENT_HDIM128_BF16"

src = open(PATH).read()

# 1. Drop unwanted .cu source lines (keep flash_api.cpp and the KEEP list).
out_lines, dropped = [], 0
for line in src.splitlines(keepends=True):
    m = re.search(r'"csrc/flash_attn/src/(flash_\w+\.cu)"', line)
    if m and m.group(1) not in KEEP:
        dropped += 1
        continue
    out_lines.append(line)
src = "".join(out_lines)

# 2. Add the define to the nvcc flag list (anchor: an existing DISABLE flag) and to
#    the host compiler_c17_flag list.
if DEFINE not in src:
    src = src.replace(
        '    "-DFLASHATTENTION_DISABLE_BACKWARD",\n',
        '    "-DFLASHATTENTION_DISABLE_BACKWARD",\n    "%s",\n' % DEFINE,
        1,
    )
    src = re.sub(
        r'(compiler_c17_flag=\["-O3", "-std=c\+\+17")',
        r'\1, "%s"' % DEFINE,
        src,
        count=1,
    )

open(PATH, "w").write(src)
kept = len([l for l in src.splitlines() if ".cu\"" in l and "csrc/flash_attn/src" in l])
print("dropped %d .cu sources, kept %d" % (dropped, kept))
print("nvcc define:", src.count(DEFINE), "occurrences")
