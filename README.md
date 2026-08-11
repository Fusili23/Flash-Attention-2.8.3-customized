# Flash-Attention-2.8.3-customized

FlashAttention v2.8.3 with a multi-stage cp.async K/V shared-memory pipeline
for the split-KV decode kernel, targeting Jetson Orin Nano (sm_87, Ampere).

Base: upstream FlashAttention v2.8.3 source snapshot (`.github/workflows`
removed; `csrc/cutlass` is the upstream-pinned submodule). The customization
commits are replayed on top with original authorship.

## What is different from upstream

- `flash_fwd_splitkv_kernel` gets a kStages 1..4 rotating cp.async pipeline
  for K/V tiles (upstream is single-buffered with full `wait_group 0` drains).
- Stage count is selected at runtime via the `FA2_NUM_STAGES` environment
  variable (default 1, read once per process; use a fresh process per value).
- Decode tile for head dim 128 is kBlockN=64, so pipeline stages fit in the
  same smem footprint as one upstream tile.
- Optional `FA2_Q_IN_REGS` build-time switch hoists Q into registers once.
- Narrow experiment build (hdim128 + bf16 only) wired into `setup.py`.

## Measured on Jetson Orin Nano (decode, hdim128, bf16, B=1 H=8)

kStages=2 (double buffering) is the best setting: 3.1% faster than stages=1
at KV=4096 (bandwidth-saturated) and 4.5% faster at KV=1024. Stages >= 3 lose
to the shared-memory occupancy cliff (blocks/SM drops 2 to 1). Against
pristine v2.8.3 end to end: about 2.2% faster at KV=4096 and 6.9% at KV=1024.
