----------------------------- MODULE EmptyApplyArm -----------------------------
\* applying the empty Empty in an IF or CASE arm is TLC's error only in a state
\* that takes the arm: with Step = 2, x stays even and no state does; with
\* Step = 1, x = 1 takes the IF's arm
EXTENDS Naturals
CONSTANT Step
VARIABLE x
Empty == [n \in {} |-> 0]
Init == x = 0
Next == x' = (CASE x = 3 -> Empty[x]
                [] OTHER -> IF x % 2 = 1 THEN Empty[x] ELSE x + Step) % 4
Inv == x \in 0..3
==============================================================================
