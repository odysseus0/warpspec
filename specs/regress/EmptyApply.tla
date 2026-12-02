------------------------------ MODULE EmptyApply ------------------------------
\* applying the empty Empty is TLC's error only for a member of Big, which
\* x = 2 reaches when Limit is 4 and no state reaches when it is 5; s mixes sets
\* of one and two runtime members
EXTENDS Naturals
CONSTANT Limit
VARIABLES x, s
Empty == [n \in {} |-> 0]
Big == {y \in {x, x + 3} : y > Limit}
Init == x = 0 /\ s = {}
Next == /\ x' = (x + 1) % 3
        /\ s' = IF x = 0 THEN {x'} ELSE {x', x}
Inv == \A y \in Big : Empty[y + x] = 0
==============================================================================
