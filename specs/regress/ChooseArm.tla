------------------------------ MODULE ChooseArm ------------------------------
\* CHOOSE stops at the first element that satisfies its body, so applying the empty
\* Empty for a later element is never reached; with Pick = 1, S is empty at x = 1 and
\* CHOOSE has no element to take, TLC's error
EXTENDS Naturals
CONSTANT Pick
VARIABLE x
Empty == [n \in {} |-> 0]
Init == x = 0
Next == x' = (x + 1) % 2
S == IF x = 0 THEN {x, x + 2} ELSE IF Pick = 1 THEN {} ELSE {x}
Inv == (CHOOSE i \in S : IF i = x THEN TRUE ELSE Empty[x] = 0) = x
==============================================================================
