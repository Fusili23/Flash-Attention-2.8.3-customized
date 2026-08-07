// Inspired by
// https://github.com/NVIDIA/DALI/blob/main/include/dali/core/static_switch.h
// and https://github.com/pytorch/pytorch/blob/master/aten/src/ATen/Dispatch.h

#pragma once

/// @param COND       - a boolean expression to switch by
/// @param CONST_NAME - a name given for the constexpr bool variable.
/// @param ...       - code to execute for true and false
///
/// Usage:
/// ```
/// BOOL_SWITCH(flag, BoolConst, [&] {
///     some_function<BoolConst>(...);
/// });
/// ```

#define BOOL_SWITCH(COND, CONST_NAME, ...)      \
  [&] {                                         \
    if (COND) {                                 \
      constexpr static bool CONST_NAME = true;  \
      return __VA_ARGS__();                     \
    } else {                                    \
      constexpr static bool CONST_NAME = false; \
      return __VA_ARGS__();                     \
    }                                           \
  }()

// Selects the split-KV kernel's K/V smem pipeline depth at launch time, so sweeping
// stage counts costs no rebuild. Anything other than 2..4 maps to the upstream
// single-buffered path.
#define STAGES_SWITCH(NUM_STAGES, CONST_NAME, ...) \
  [&] {                                            \
    if (NUM_STAGES == 2) {                         \
      constexpr static int CONST_NAME = 2;         \
      return __VA_ARGS__();                        \
    } else if (NUM_STAGES == 3) {                  \
      constexpr static int CONST_NAME = 3;         \
      return __VA_ARGS__();                        \
    } else if (NUM_STAGES == 4) {                  \
      constexpr static int CONST_NAME = 4;         \
      return __VA_ARGS__();                        \
    } else {                                       \
      constexpr static int CONST_NAME = 1;         \
      return __VA_ARGS__();                        \
    }                                              \
  }()

#ifdef FLASHATTENTION_DISABLE_DROPOUT
  #define DROPOUT_SWITCH(COND, CONST_NAME, ...) \
  [&] {                                         \
    constexpr static bool CONST_NAME = false;   \
    return __VA_ARGS__();                       \
  }()
#else
  #define DROPOUT_SWITCH BOOL_SWITCH
#endif

#ifdef FLASHATTENTION_DISABLE_ALIBI
  #define ALIBI_SWITCH(COND, CONST_NAME, ...)   \
  [&] {                                         \
    constexpr static bool CONST_NAME = false;   \
    return __VA_ARGS__();                       \
  }()
#else
  #define ALIBI_SWITCH BOOL_SWITCH
#endif

#ifdef FLASHATTENTION_DISABLE_UNEVEN_K
  #define EVENK_SWITCH(COND, CONST_NAME, ...)   \
  [&] {                                         \
    constexpr static bool CONST_NAME = true;    \
    return __VA_ARGS__();                       \
  }()
#else
  #define EVENK_SWITCH BOOL_SWITCH
#endif

#ifdef FLASHATTENTION_DISABLE_SOFTCAP
  #define SOFTCAP_SWITCH(COND, CONST_NAME, ...)   \
  [&] {                                         \
    constexpr static bool CONST_NAME = false;    \
    return __VA_ARGS__();                       \
  }()
#else
  #define SOFTCAP_SWITCH BOOL_SWITCH
#endif

#ifdef FLASHATTENTION_DISABLE_LOCAL
  #define LOCAL_SWITCH(COND, CONST_NAME, ...)   \
  [&] {                                         \
    constexpr static bool CONST_NAME = false;    \
    return __VA_ARGS__();                       \
  }()
#else
  #define LOCAL_SWITCH BOOL_SWITCH
#endif

#ifdef FA2_EXPERIMENT_HDIM128_BF16
  // COND is `!params.is_bf16`, so a true COND means fp16 was requested.
  #define FP16_SWITCH(COND, ...)             \
  [&] {                                      \
    TORCH_CHECK(!(COND), "This build only supports bf16 "                        \
                         "(FA2_EXPERIMENT_HDIM128_BF16).");                      \
    using elem_type = cutlass::bfloat16_t;   \
    return __VA_ARGS__();                    \
  }()
#else
#define FP16_SWITCH(COND, ...)               \
  [&] {                                      \
    if (COND) {                              \
      using elem_type = cutlass::half_t;     \
      return __VA_ARGS__();                  \
    } else {                                 \
      using elem_type = cutlass::bfloat16_t; \
      return __VA_ARGS__();                  \
    }                                        \
  }()
#endif

// FA2_EXPERIMENT_HDIM128_BF16 builds only the head-dim 128 / bf16 instantiations.
// This is the decode configuration under study; dropping the other 44 translation
// units takes a full rebuild from ~2 h to ~10 min on the Jetson. Unsupported shapes
// fail loudly rather than silently computing with the wrong instantiation.
#ifdef FA2_EXPERIMENT_HDIM128_BF16
  #define HEADDIM_SWITCH(HEADDIM, ...)     \
  [&] {                                    \
    TORCH_CHECK(HEADDIM > 64 && HEADDIM <= 128,                                  \
                "This build only supports head_size in (64, 128] "               \
                "(FA2_EXPERIMENT_HDIM128_BF16).");                               \
    constexpr static int kHeadDim = 128;   \
    return __VA_ARGS__();                  \
  }()
#else
#define HEADDIM_SWITCH(HEADDIM, ...)   \
  [&] {                                    \
    if (HEADDIM <= 32) {                   \
      constexpr static int kHeadDim = 32;  \
      return __VA_ARGS__();                \
    } else if (HEADDIM <= 64) {            \
      constexpr static int kHeadDim = 64;  \
      return __VA_ARGS__();                \
    } else if (HEADDIM <= 96) {            \
      constexpr static int kHeadDim = 96;  \
      return __VA_ARGS__();                \
    } else if (HEADDIM <= 128) {           \
      constexpr static int kHeadDim = 128; \
      return __VA_ARGS__();                \
    } else if (HEADDIM <= 192) {           \
      constexpr static int kHeadDim = 192; \
      return __VA_ARGS__();                \
    } else if (HEADDIM <= 256) {           \
      constexpr static int kHeadDim = 256; \
      return __VA_ARGS__();                \
    }                                      \
  }()
#endif
