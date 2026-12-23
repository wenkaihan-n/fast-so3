"""Exact low-product SO(3) Clebsch-Gordan and MACE degree-2 operators in e3nn convention."""

from .catalog import (
    active_monomial_factors,
    active_pair_factors,
    distinct_pair_joint_factors,
    load_algorithm_db,
    load_cg_factors,
    load_joint_factors,
    load_mace_sym2_factors,
    natural_parity_paths,
    wigner_3j_target,
)
from .modules import (
    FastBilinearCG,
    FastChannelWiseConv,
    FastJointEquivariantLayer,
    FastMACESym2,
)

__all__ = [
    "active_monomial_factors",
    "active_pair_factors",
    "distinct_pair_joint_factors",
    "load_algorithm_db",
    "load_cg_factors",
    "load_joint_factors",
    "load_mace_sym2_factors",
    "natural_parity_paths",
    "wigner_3j_target",
    "FastBilinearCG",
    "FastChannelWiseConv",
    "FastJointEquivariantLayer",
    "FastMACESym2",
]

__version__ = "0.1.0"
