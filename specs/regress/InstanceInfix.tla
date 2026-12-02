---------------------------- MODULE InstanceInfix ----------------------------
\* L's \oplus reads nothing of L, so it means the same under its own symbol
EXTENDS Naturals
VARIABLE x
L == INSTANCE InstanceInfixLib WITH y <- x
Init == x = 0
Next == L!Step
Inv == L!Ok
==============================================================================
