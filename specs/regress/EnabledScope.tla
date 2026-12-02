---- MODULE EnabledScope ----
\* Which substituted variables an ENABLED primes as its own: those of the instances that
\* enclose the module stating it, never those of an instance that module makes or of a
\* caller's argument, as TLC evaluates them
EXTENDS Naturals
VARIABLES x, y
I == INSTANCE EnabledScopeC WITH c <- x, d <- x
M == INSTANCE EnabledScopeM WITH w <- x
R == INSTANCE EnabledScopeC WITH c <- y, d <- y
INSTANCE EnabledScopeW WITH c <- x, d <- x
Init == x = 0 /\ y = 0
Next == x' = 1 - x /\ y' = y
Inv == /\ I!CanGo
       /\ ~M!NestedGo
       /\ ~M!Check(R!Step)
       /\ BareGo
       /\ ~ENABLED I!Step
====
