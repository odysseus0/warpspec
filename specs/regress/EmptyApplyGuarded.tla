---------------------------- MODULE EmptyApplyGuarded ----------------------------
\* TLC evaluates a conjunct only when the ones before it hold, and the right side of an
\* implication only when its left side does, so none of the reads of the empty Empty below
\* is reached, in an IF arm, a CASE arm or under a quantifier
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = (x + 1) % 2
Empty == [n \in {} |-> 0]
S == IF x = 0 THEN {x} ELSE {x}
Inv == /\ IF x = 0 THEN ~((x = 1) /\ Empty[x] = 0) ELSE TRUE
       /\ CASE x = 0 -> ~((x = 1) /\ Empty[x] = 0) [] OTHER -> TRUE
       /\ \A i \in S : (x # i) => Empty[x] = 0
       /\ \/ x \in {0, 1}
          \/ Empty[x] = 0
==============================================================================
