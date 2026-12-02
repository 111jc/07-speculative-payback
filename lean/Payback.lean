import Std

namespace Payback

variable {α : Type} [DecidableEq α]

/-- The budget counts new tokens, including the first emitted EOS. -/
def greedy (next : List α → α) (eos : α) (h : List α) : Nat → List α
  | 0 => []
  | n+1 =>
    let x := next h
    if x = eos then [x] else x :: greedy next eos (h ++ [x]) n

/-- A verification round returns the emitted tokens and the *live* remaining
budget. EOS makes the remaining budget zero even if nominal space remains. -/
def verify (next : List α → α) (eos : α) (h : List α) :
    Nat → List α → List α × Nat
  | 0, _ => ([], 0)
  | n+1, ds =>
    let x := next h
    if x = eos then ([x], 0) else
      match ds with
      | [] => ([x], n)
      | d :: more =>
        if d = x then
          let tail := verify next eos (h ++ [x]) n more
          (x :: tail.1, tail.2)
        else ([x], n)

theorem remaining_le (next : List α → α) (eos : α) (h : List α)
    (n : Nat) (ds : List α) : (verify next eos h n ds).2 ≤ n := by
  induction n generalizing h ds with
  | zero => simp [verify]
  | succ n ih =>
    by_cases stop : next h = eos
    · cases ds <;> simp [verify, stop]
    · cases ds with
      | nil => simp [verify, stop]
      | cons d more =>
        by_cases hit : d = next h
        · simpa [verify, stop, hit] using Nat.le_trans (ih (h ++ [next h]) more) (Nat.le_succ n)
        · simp [verify, stop, hit]

theorem remaining_lt (next : List α → α) (eos : α) (h : List α)
    (n : Nat) (ds : List α) : (verify next eos h (n+1) ds).2 < n+1 := by
  by_cases stop : next h = eos
  · cases ds <;> simp [verify, stop]
  · cases ds with
    | nil => simp [verify, stop]
    | cons d more =>
      by_cases hit : d = next h
      · simpa [verify, stop, hit] using Nat.lt_succ_of_le (remaining_le next eos (h ++ [next h]) n more)
      · simp [verify, stop, hit]

/-- Stronger than a prefix claim: it identifies the exact greedy suffix. -/
theorem round_decompose (next : List α → α) (eos : α) (h : List α)
    (n : Nat) (ds : List α) :
    (verify next eos h n ds).1 ++
      greedy next eos (h ++ (verify next eos h n ds).1) (verify next eos h n ds).2 =
    greedy next eos h n := by
  induction n generalizing h ds with
  | zero => simp [verify, greedy]
  | succ n ih =>
    by_cases stop : next h = eos
    · cases ds <;> simp [verify, greedy, stop]
    · cases ds with
      | nil => simp [verify, greedy, stop]
      | cons d more =>
        by_cases hit : d = next h
        · simpa [verify, greedy, stop, hit, List.append_assoc] using
            congrArg (List.cons (next h)) (ih (h ++ [next h]) more)
        · simp [verify, greedy, stop, hit]

theorem round_prefix (next : List α → α) (eos : α) (h : List α)
    (n : Nat) (ds : List α) :
    ∃ tail, (verify next eos h n ds).1 ++ tail = greedy next eos h n :=
  ⟨_, round_decompose next eos h n ds⟩

/-- The policy can emit any finite draft based on history and live budget.
An empty draft is ordinary greedy; propose/verify need not agree. -/
def generate (next : List α → α) (eos : α) (policy : List α → Nat → List α)
    (h : List α) (budget : Nat) : List α :=
  match budget with
  | 0 => []
  | n+1 =>
    let b := verify next eos h (n+1) (policy h (n+1))
    b.1 ++ generate next eos policy (h ++ b.1) b.2
termination_by budget
decreasing_by exact remaining_lt _ _ _ _ _

theorem finite_eq (next : List α → α) (eos : α) (policy : List α → Nat → List α)
    (h : List α) (budget : Nat) :
    generate next eos policy h budget = greedy next eos h budget := by
  induction budget using Nat.strongRecOn generalizing h with
  | ind budget ih =>
    cases budget with
    | zero => rw [generate]; rfl
    | succ n =>
      rw [generate]
      rw [ih _ (remaining_lt next eos h n (policy h (n+1))) _]
      exact round_decompose next eos h (n+1) (policy h (n+1))

/-- A realized run may choose each draft by any stateful or external rule.
Only the emitted block and its remaining live budget constrain the trace. -/
inductive LegalRun (next : List α → α) (eos : α) : List α → Nat → List α → Prop
  | done (h : List α) : LegalRun next eos h 0 []
  | step (h : List α) (n : Nat) (ds more : List α)
      (rest : LegalRun next eos (h ++ (verify next eos h (n+1) ds).1)
          (verify next eos h (n+1) ds).2 more) :
      LegalRun next eos h (n+1) ((verify next eos h (n+1) ds).1 ++ more)

theorem trace_eq {next : List α → α} {eos : α} {h output : List α}
    {budget : Nat} (run : LegalRun next eos h budget output) :
    output = greedy next eos h budget := by
  induction run with
  | done h => rfl
  | step h n ds more rest ih =>
    rw [ih]
    exact round_decompose next eos h (n+1) ds

#print axioms round_prefix
#print axioms finite_eq
#print axioms trace_eq

end Payback
