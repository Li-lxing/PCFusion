# CausalFuse: causal discovery & intervention modules built on SPGFusion.
from .cig import (CIGGateHead, CIGWrapper, ModalityGate, STRUCTURE_VERSION,
                  snapshot_gumbel, set_gumbel_replay, clear_gumbel_replay)
from .counterfactual import SensorDegradation, intervention_consistency_loss, gate_sparsity_loss
