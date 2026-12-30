"""Transpiler stage plugins: layout_method="add_swap" and routing_method="add_swap"."""

from qiskit.passmanager.flow_controllers import ConditionalController
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import (
    ApplyLayout,
    BarrierBeforeFinalMeasurements,
    SetLayout,
    VF2Layout,
)
from qiskit.transpiler.preset_passmanagers import common
from qiskit.transpiler.preset_passmanagers.plugin import PassManagerStagePlugin

from .passes import _PROTECTION, AddSwap, AddSwapLayout, AddSwapPostLayout


def _coupling(config):
    return config.target if config.target is not None else config.coupling_map


# VF2Layout's call limits in the default layout stage of Qiskit 2.6, by
# optimisation level.
_PERFECT_LAYOUT_LIMITS = {
    1: (50_000, 1_000),
    2: (5_000_000, 10_000),
    3: (30_000_000, 100_000),
}


def _merges(optimization_level) -> bool:
    """Return True if Qiskit merges the gates on each pair of qubits after routing."""
    return optimization_level is not None and optimization_level >= 2


def _vf2_limits(config, optimization_level):
    """Return Qiskit's VF2 limits, treating our layout method like the default one.

    Qiskit switches VF2 off whenever a layout method other than its own is named, which
    is not what we want for ours.
    """
    method = (
        None
        if config.layout_method in (None, "default", "add_swap")
        else config.layout_method
    )
    return common.get_vf2_limits(optimization_level, method, config.initial_layout)


class AddSwapLayoutPlugin(PassManagerStagePlugin):
    """Layout stage for layout_method="add_swap".

    Uses the user's initial layout if there is one. Otherwise it takes a perfect layout
    from VF2Layout if one exists, and falls back to AddSwapLayout.
    """

    def pass_manager(self, pass_manager_config, optimization_level=None):
        """Build the layout stage."""
        config = pass_manager_config

        def no_layout(property_set):
            return not property_set["layout"]

        layout = PassManager(SetLayout(config.initial_layout))
        if (limits := _PERFECT_LAYOUT_LIMITS.get(optimization_level)) is not None:
            vf2 = VF2Layout(
                coupling_map=config.coupling_map,
                target=config.target,
                seed=-1,
                call_limit=limits,
            )
            layout.append(ConditionalController(vf2, condition=no_layout))
        call_limit, _ = _vf2_limits(config, optimization_level)
        layout.append(
            ConditionalController(
                [
                    BarrierBeforeFinalMeasurements(_PROTECTION),
                    AddSwapLayout(
                        _coupling(config),
                        seed=config.seed_transpiler,
                        vf2_post_layout=call_limit is not None,
                        merge=_merges(optimization_level),
                    ),
                ],
                condition=no_layout,
            )
        )
        return layout + common.generate_embed_passmanager(_coupling(config))


class AddSwapRoutingPlugin(PassManagerStagePlugin):
    """Routing stage for routing_method="add_swap".

    Routes with AddSwap, with Qiskit's usual checks around it. Wherever Qiskit would run
    VF2PostLayout, and after a perfect layout too, AddSwapPostLayout moves the routed
    circuit instead.
    """

    def pass_manager(self, pass_manager_config, optimization_level=None):
        """Build the routing stage."""
        config = pass_manager_config
        moved = (
            config.target is not None
            and _vf2_limits(config, optimization_level)[0] is not None
        )
        settings = {
            "seed": config.seed_transpiler,
            "merge": _merges(optimization_level),
        }
        routing = common.generate_routing_passmanager(
            AddSwap(_coupling(config), vf2_post_layout=moved, **settings),
            config.target,
            coupling_map=config.coupling_map,
            use_barrier_before_measurement=True,
        )
        if moved:
            routing.append(AddSwapPostLayout(config.target, **settings))
            routing.append(
                ConditionalController(
                    ApplyLayout(), condition=lambda found: found["post_layout"]
                )
            )
        return routing
