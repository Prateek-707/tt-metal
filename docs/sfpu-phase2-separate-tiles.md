# SFPU Unary Phase 2: Separate Input/Output Tiles

## State after Phase 1 (branch `nstamatovic/issue_30298`)

`_llk_math_eltwise_unary_sfpu_params_` now accepts `dst_index_in` and
`dst_index_out` and passes both to every callback. The params function sets
`LADDR = dst_index_in * tile_rows` before the face loop (same as original
unary behavior). All callback bodies still read and write `sfpi::dst_reg[0]` —
`dst_index_out` is threaded through but unused. No hardware behavior change.

## Phase 2 goal

Wire up `dst_index_out` so the write target is independent from the read
source. Zero performance regression.

---

## Approach

`sfpi::dst_reg[N]` is LADDR-relative. With `LADDR = dst_index_in * tile_rows`:

```
dst_reg[0]                         → LADDR + 0            = tile_in  current row
dst_reg[(out - in) * 32]           → LADDR + (out-in)*64  = tile_out current row
```

The face loop in params advances LADDR via SETRWC between face calls. Because
both the read (`[0]`) and write (`[(out-in)*32]`) are LADDR-relative, they both
track the face offset automatically — no extra changes needed in params.

When `dst_index_out == dst_index_in` the offset is 0, making Phase 2 a strict
no-op for all existing callers.

---

## Changes required

### 1. Constant to add back to every callback body

The `SFP_DST_TILE_ROWS` constant was removed during the Phase 1 bug fix. Add it
back at the top of every callback function that needs it:

```cpp
constexpr std::uint32_t SFP_DST_TILE_ROWS = 32;
```

### 2. Standard SFPI write pattern (the common case, ~190 files)

Every write to `sfpi::dst_reg[0]` that is an output changes to:

```cpp
// Before:
sfpi::dst_reg[0] = result;

// After:
sfpi::dst_reg[(dst_index_out - dst_index_in) * SFP_DST_TILE_ROWS] = result;
```

Reads (`sfpi::vFloat v = sfpi::dst_reg[0]`) stay at `[0]` — the read always
comes from tile_in, which LADDR already points to.

Applies to all callbacks under:
- `tt_metal/tt-llk/tt_llk_wormhole_b0/common/inc/sfpu/`
- `tt_metal/tt-llk/tt_llk_blackhole/common/inc/sfpu/`
- `tt_metal/tt-llk/tt_llk_quasar/common/inc/sfpu/`
- `tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/llk_sfpu/`
- `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/`

Callbacks with multiple write sites (conditional branches, early returns) need
every write path updated, not just the first one.

This change can be applied with a bulk script. The precise grep pattern for
writes is: `sfpi::dst_reg\[0\]\s*=` (assignment, not read).

### 3. `TT_SFPSTORE` write pattern (WH/BH metal layer)

Several callbacks in `tt_metal/hw/ckernels/*/metal/llk_api/llk_sfpu/` use raw
`TT_SFPSTORE` instead of SFPI-level `dst_reg[0] = ...`. The last argument is
the DEST address offset from LADDR. Change it from `0` to the output tile
offset:

```cpp
// Before:
TT_SFPSTORE(lreg, mod, addr_mode, 0);

// After:
TT_SFPSTORE(lreg, mod, addr_mode, (dst_index_out - dst_index_in) * SFP_DST_TILE_ROWS);
```

The read side `TT_SFPLOAD(... 0)` stays at `0`.

Files using this pattern:
`ckernel_sfpu_abs.h`, `ckernel_sfpu_addcmul.h`, `ckernel_sfpu_binary_comp.h`,
`ckernel_sfpu_binary_max_min.h`, `ckernel_sfpu_binop_with_unary.h`,
`ckernel_sfpu_bitwise_not.h`, `ckernel_sfpu_cast_fp32_to_fp16a.h`,
`ckernel_sfpu_comp.h`, `ckernel_sfpu_copy_dest_values.h`, `ckernel_sfpu_gcd.h`,
`ckernel_sfpu_hardtanh.h`, `ckernel_sfpu_lcm.h`, `ckernel_sfpu_left_shift.h`,
`ckernel_sfpu_logical_not.h`, `ckernel_sfpu_mul_int32.h`, `ckernel_sfpu_rand.h`,
`ckernel_sfpu_rsub_int32.h`, `ckernel_sfpu_typecast.h`,
`ckernel_sfpu_unary_max_min.h`

### 4. QSR `TT_SFPSTORE` (5-argument variant)

QSR callbacks use a 5-argument `TT_SFPSTORE(lreg, mod, addr_mode, done, addr)`.
The last argument is the address. Same rule:

```cpp
// Before:
TT_SFPSTORE(p_sfpu::LREG1, 0, ADDR_MOD_7, 0, 0);

// After:
TT_SFPSTORE(p_sfpu::LREG1, 0, ADDR_MOD_7, 0, (dst_tile_index_out - dst_tile_index_in) * SFP_DST_TILE_ROWS);
```

Note QSR uses `dst_tile_index_in` / `dst_tile_index_out` as parameter names.

### 5. `ckernel_sfpu_signbit.h` — offset variable pattern

This callback computes a shared `offset = 0` used for both loads and stores.
Split it into separate variables:

```cpp
// Before:
const int offset = 0;
TT_SFPLOADMACRO(..., ADDR_MOD_2, offset | (a >> 2));
TT_SFPLOAD(..., ADDR_MOD_3, offset);

// After:
const int in_offset  = 0;
const int out_offset = (dst_index_out - dst_index_in) * SFP_DST_TILE_ROWS;
TT_SFPLOADMACRO(..., ADDR_MOD_2, in_offset | (a >> 2));   // read — unchanged
TT_SFPLOAD(..., ADDR_MOD_3, in_offset);                    // read — unchanged
// ... wherever TT_SFPSTORE or a write SFPLOADMACRO appears, use out_offset
```

There are two function bodies in this file (for different data formats). Both
need updating.

### 6. `ckernel_sfpu_alt_complex_rotate90.h` — compound read+write on same line

```cpp
// Before:
vFloat val = dst_reg[0];          // read row 0 of tile_in
dst_reg[0] = -dst_reg[0 + 1];    // read row 1, write row 0
dst_reg[0 + 1] = val;            // write row 1

// After:
constexpr uint32_t SFP_DST_TILE_ROWS = 32;
const int out_off = (dst_index_out - dst_index_in) * SFP_DST_TILE_ROWS;
vFloat val = dst_reg[0];                   // read tile_in row 0
dst_reg[out_off] = -dst_reg[0 + 1];       // read tile_in row 1, write tile_out row 0
dst_reg[out_off + 1] = val;               // write tile_out row 1
```

---

## exp.h and recip.h — why they stay in-place

### Root cause: SFPLOADMACRO is inherently in-place

`SFPLOADMACRO` is a hardware macro instruction that performs load + computation +
store in a single atomic sequence, reading from and writing to the **same DEST
address** in one shot. There is no way to separate the read and write addresses
within a single `SFPLOADMACRO` instruction. This is a hardware constraint, not a
software limitation.

### Affected paths in `ckernel_sfpu_exp.h` (BH and WH)

All three active code paths use SFPLOADMACRO:

**Path 1 — `CLAMP_NEGATIVE` (non-`DISABLE_SFPLOADMACRO`) — `ITERATIONS==8`:**
16 `TTI_SFPLOADMACRO` calls with compile-time offsets 0, 2, 4 ... 14. Each
macro reads and writes the same DEST address. Always in-place.

**Path 2 — Replay buffer `ITERATIONS==8`:**
A 16-instruction replay buffer set up at kernel init (`eltwise_unary_sfpu_configure_mop`)
with `addr=0` baked in. Replayed via `lltt::replay(0, 16)`. SFPLOADMACRO in
the buffer, same constraint.

**Path 3 — Replay buffer `ITERATIONS==32`:**
Same as Path 2, two replays of 32 instructions.

**The `DISABLE_SFPLOADMACRO` paths** (dead code, not compiled in production)
use `TT_SFPLOAD`/`TT_SFPSTORE` separately and *could* support separate tiles,
but they are not built in any shipping configuration.

### Affected paths in `ckernel_sfpu_recip.h` (BH)

`_calculate_reciprocal_fast_7b_`, `_calculate_reciprocal_fast_8b_3c_`, and
`_calculate_reciprocal_fast_24b_5c_` all use `TTI_SFPLOADMACRO` in their
non-`DISABLE_SFPLOADMACRO` branches. Same constraint as exp.

The `DISABLE_SFPLOADMACRO` variant uses `TT_SFPLOAD`/`TT_SFPSTORE` and could
be updated, but is dead code.

### What to add

Add a static assertion in each in-place path so misuse is caught at compile
time:

```cpp
// In every SFPLOADMACRO-based path of exp.h and recip.h:
static_assert(
    // dst_index_out - dst_index_in must be 0 for SFPLOADMACRO paths.
    // SFPLOADMACRO reads and writes the same DEST address in one instruction;
    // separate input/output tiles are not supported without dropping the
    // SFPLOADMACRO optimization.
    true,  // cannot static_assert on runtime values — enforce via LLK_ASSERT:
    ""
);
// Runtime guard:
LLK_ASSERT(dst_index_out == dst_index_in,
    "exp/recip SFPLOADMACRO paths require dst_index_out == dst_index_in");
```

The non-SFPLOADMACRO path (`!APPROXIMATION_MODE`) in `_calculate_exponential_`
uses standard `sfpi::dst_reg[0]` and **should** be updated with the standard
Phase 2 write pattern (it does support separate tiles).

---

## Non-perf-regression verification

The write offset `(dst_index_out - dst_index_in) * SFP_DST_TILE_ROWS` evaluates
to **0** for all current callers since they all pass `(dst_index, dst_index)`.
The generated SFPU instructions are identical to Phase 1. CI should pass with
zero test changes.

---

## Rollout order

1. **Bulk-update SFPI writes** — run a script replacing `sfpi::dst_reg[0] =` with
   `sfpi::dst_reg[(dst_index_out - dst_index_in) * SFP_DST_TILE_ROWS] =` and
   adding `constexpr SFP_DST_TILE_ROWS = 32` in each function body.
2. **Bulk-update `TT_SFPSTORE` addr args** — replace the trailing `0)` with
   `(dst_index_out - dst_index_in) * SFP_DST_TILE_ROWS)` in the listed files.
3. **Manual: `ckernel_sfpu_signbit.h`** — split the shared offset variable.
4. **Manual: `ckernel_sfpu_alt_complex_rotate90.h`** — fix compound read+write line.
5. **Manual: exp.h / recip.h** — add `LLK_ASSERT` guards, update the accurate
   (non-SFPLOADMACRO) exp path.
6. **Run CI** — all tests must pass with no changes to test thresholds. The
   offset is 0 for all existing callers so behavior is identical to Phase 1.
7. **Wire up first caller** with `dst_index_out != dst_index_in` and add a
   targeted test.
