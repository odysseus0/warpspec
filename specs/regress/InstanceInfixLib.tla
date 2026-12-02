--------------------------- MODULE InstanceInfixLib ---------------------------
EXTENDS Naturals
VARIABLE y
Wrap(v) == v % 5
a \oplus b == Wrap(a + b)
Step == \/ y' = y \oplus 2
        \/ y' = y \oplus 3
Ok == y \oplus 0 < 5
==============================================================================
