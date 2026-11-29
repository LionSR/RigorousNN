/-
Copyright (c) 2026 RigorousNN contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: RigorousNN contributors
-/
module

public import RigorousNN.Autoregressive.PointerJump

/-!
# Two shared heads for independently chosen hop counts

Alongside the squaring jump table, each token holds its own cursor and
little-endian hop count. The second head reads the jump table at the cursor.
A binary multiplexer conditionally advances it. The same affine clock shift
and block are used in every round, including after all requested bits vanish.
-/

@[expose] public section

namespace RigorousNN.Autoregressive.VariableHop

open PointerJump

@[ext] structure State (n b h : ℕ) where
  jumps : Fin n → Fin b → ℝ
  cursors : Fin n → Fin b → ℝ
  budgets : Fin n → Fin h → ℝ

/-- Two separate head outputs may have unrelated numerical errors. -/
structure Noise (n b : ℕ) where
  jump : Fin n → Fin b → ℝ
  cursor : Fin n → Fin b → ℝ

/-- The low bit of a register, or zero for an empty register. -/
def first {h : ℕ} {A : Type*} [Zero A] (x : Fin h → A) : A :=
  if hpos : 0 < h then x ⟨0,hpos⟩ else 0

/-- Fixed zero-padded linear shift. -/
def shift {h : ℕ} {A : Type*} [Zero A] (x : Fin h → A) (j : Fin h) : A :=
  if hj : j.val + 1 < h then x ⟨j.val+1,hj⟩ else 0

/-- Two ReLU units select old or proposed bits according to the binary flag. -/
noncomputable def mux (flag proposed old : ℝ) : ℝ :=
  max (proposed + flag - 1) 0 + max (old - flag) 0

theorem mux_bits (flag a z : Fin 2) :
    mux (flag.val : ℝ) a.val z.val = ((if flag = 1 then a else z).val : ℝ) := by
  fin_cases flag <;> fin_cases a <;> fin_cases z <;> norm_num [mux]

/-- Both heads use the same positional keys and table of jump bits. Their two
queries come from the current jump and current cursor respectively. -/
noncomputable def block {n b h : ℕ} (x : State n b h) (err : Noise n b) : State n b h :=
  let current := route x.cursors x.jumps err.cursor
  ⟨route x.jumps x.jumps err.jump,
   fun i k => mux (first (x.budgets i)) (current i k) (x.cursors i k),
   fun i => shift (x.budgets i)⟩

noncomputable def pack {n b h : ℕ} (hsize : n ≤ 2 ^ b) (p z : Fin n → Fin n)
    (bits : Fin n → Fin h → Fin 2) : State n b h :=
  ⟨encode hsize p, encode hsize z, fun i k => (bits i k).val⟩

private theorem first_cast {h : ℕ} (x : Fin h → Fin 2) :
    first (fun j => ((x j).val : ℝ)) = (first x).val := by
  unfold first
  split <;> simp

private theorem shift_cast {h : ℕ} (x : Fin h → Fin 2) (j : Fin h) :
    shift (fun k => ((x k).val : ℝ)) j = (shift x j).val := by
  unfold shift
  split <;> simp

theorem block_exact {n b h : ℕ} (hsize : n ≤ 2 ^ b) (p z : Fin n → Fin n)
    (bits : Fin n → Fin h → Fin 2) (err : Noise n b)
    (hp : ∀ i k, |err.jump i k| ≤ 1 / 12) (hz : ∀ i k, |err.cursor i k| ≤ 1 / 12) :
    block (pack hsize p z bits) err =
      pack hsize (p ∘ p) (fun i => if first (bits i) = 1 then p (z i) else z i)
        (fun i => shift (bits i)) := by
  apply State.ext
  · exact layer_square hsize p _ hp
  · have hr := route_exact hsize z (fun j => digits hsize (p j)) err.cursor hz
    funext i k
    change mux (first (fun t => ((bits i t).val : ℝ)))
      (route (encode hsize z) _ err.cursor i k) _ = _
    change mux (first (fun t => ((bits i t).val : ℝ)))
      (route (encode hsize z) (fun j c => ((digits hsize (p j) c).val : ℝ)) err.cursor i k)
      _ = _
    rw [first_cast, hr]
    change mux _ _ ((digits hsize (z i) k).val : ℝ) = _
    rw [mux_bits]
    by_cases hf : first (bits i) = 1 <;> simp [hf, pack, encode]
  · funext i k
    exact shift_cast _ _

/-- Missing high bits of the requested number are zero. -/
def padded {h : ℕ} (bits : Fin h → Fin 2) (k : ℕ) : Fin 2 :=
  if hk : k < h then bits ⟨k,hk⟩ else 0

def remaining {h : ℕ} (bits : Fin h → Fin 2) (r : ℕ) (j : Fin h) : Fin 2 :=
  padded bits (r + j.val)

def used {h : ℕ} (bits : Fin h → Fin 2) (r : ℕ) : ℕ :=
  ∑ j ∈ Finset.range r, (padded bits j).val * 2^j

private theorem first_remaining {h : ℕ} (bits : Fin h → Fin 2) (r : ℕ) :
    first (remaining bits r) = padded bits r := by
  unfold first
  split
  · simp [remaining]
  · simp [padded, show ¬r < h by omega]

private theorem shift_remaining {h : ℕ} (bits : Fin h → Fin 2) (r : ℕ) :
    shift (remaining bits r) = remaining bits (r+1) := by
  funext j
  simp only [shift, remaining]
  split
  · congr 1
    omega
  · simp [padded, show ¬r + 1 + j.val < h by omega]

private theorem used_succ {h : ℕ} (bits : Fin h → Fin 2) (r : ℕ) :
    used bits (r+1) = if padded bits r = 1 then 2^r + used bits r else used bits r := by
  rw [used, Finset.sum_range_succ]
  have hd : padded bits r = 0 ∨ padded bits r = 1 := by omega
  rcases hd with hd | hd <;> simp [hd, used, Nat.add_comm]

noncomputable def run {n b h : ℕ} (initial : State n b h) (err : ℕ → Noise n b) :
    ℕ → State n b h
  | 0 => initial
  | r+1 => block (run initial err r) (err r)

/-- The complete intermediate invariant, including the squaring table, each
independent cursor after the processed low bits, and the unused high bits. -/
theorem run_bits {n b h : ℕ} (hsize : n ≤ 2 ^ b) (f start : Fin n → Fin n)
    (bits : Fin n → Fin h → Fin 2) (err : ℕ → Noise n b)
    (hp : ∀ t i k, |(err t).jump i k| ≤ 1 / 12) (hz : ∀ t i k, |(err t).cursor i k| ≤ 1 / 12)
    (r : ℕ) :
    run (pack hsize f start bits) err r = pack hsize (f^[2^r])
      (fun i => f^[used (bits i) r] (start i)) (fun i => remaining (bits i) r) := by
  induction r with
  | zero =>
    have hz (i : Fin n) : remaining (bits i) 0 = bits i := by
      funext j
      simp [remaining, padded, j.isLt]
    simp [run, used, hz]
  | succ r ih =>
    rw [run, ih, block_exact hsize _ _ _ _ (hp r) (hz r), pow_succ, Nat.mul_two,
      Function.iterate_add]
    congr 1
    · funext i
      rw [first_remaining, used_succ]
      split <;> simp [Function.iterate_add_apply]
    · funext i
      exact shift_remaining _ _

theorem used_all {h : ℕ} (bits : Fin h → Fin 2) :
    used bits h = (finFunctionFinEquiv bits).val := by
  rw [finFunctionFinEquiv_apply, used, ← Fin.sum_univ_eq_sum_range]
  exact Finset.sum_congr rfl fun j _ => by simp [padded, j.isLt]

/-- After h applications, two tied ordinary softmax heads compute every
requested iterate, with unrelated starting positions and counts in [0,2^h).
Arbitrary underlying functional graphs, including cycles, are allowed. -/
theorem all_hop_counts {n b h : ℕ} (hsize : n ≤ 2 ^ b) (f start : Fin n → Fin n)
    (hops : Fin n → Fin (2 ^ h)) (err : ℕ → Noise n b)
    (hp : ∀ t i k, |(err t).jump i k| ≤ 1 / 12) (hz : ∀ t i k, |(err t).cursor i k| ≤ 1 / 12) :
    (run (pack hsize f start (fun i => digits (le_refl (2 ^ h)) (hops i))) err h).cursors =
      encode hsize (fun i => f^[(hops i).val] (start i)) := by
  rw [run_bits hsize f start _ err hp hz]
  simp [pack, used_all, digits]

end RigorousNN.Autoregressive.VariableHop
