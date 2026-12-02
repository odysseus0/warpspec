---- MODULE EnabledScopeC ----
VARIABLES c, d
Step == c' = 1 /\ d' = 2
CanGo == ENABLED Step
====
