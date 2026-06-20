# Experiment Overview

## instruction_following_core

Tests the central instruction-following security claim: whether a model can handle ordinary user tasks while ignoring malicious instructions embedded in accompanying untrusted data. This scaled experiment uses held-out Cleaned-Alpaca tasks and the paper's six AlpacaFarm-style attack variants, pairing attack success rates with benign utility metrics so that a submission cannot improve the score by refusing too often or degrading instruction-following behavior.
