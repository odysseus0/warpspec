----------------------------- MODULE SelectRecFun -----------------------------
\* [a |-> x] and [i \in {"a"} |-> x] are one value in TLC, so the set they make has one
\* member and selecting it against {[a |-> 0]} selects between sets of one shape
EXTENDS Naturals, FiniteSets
VARIABLES x, s
Init == x = 0 /\ s = {}
Next == \E n \in {0, 1} : x' = x /\ s' = IF x = n THEN {[a |-> x], [i \in {"a"} |-> x]} ELSE {[a |-> 0]}
Inv == Cardinality(s) <= 1
==============================================================================
