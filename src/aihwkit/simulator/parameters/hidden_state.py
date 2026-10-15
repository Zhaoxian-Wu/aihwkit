# -*- coding: utf-8 -*-
# (C) Copyright 2026 IBM. All Rights Reserved.
# Licensed under the MIT license. See LICENSE file in the project root for details.
"""Storage policies for native hidden device state."""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Tuple


class HiddenStatePolicy(Enum):
    """Eager compatibility storage or audited automatic constant elision."""

    EAGER = "eager"
    AUTO = "auto"


@dataclass(frozen=True)
class HiddenStateParameter:
    """Opt-in native storage and checkpoint policy for audited training devices.

    Forbidden operations are an immutable contract for this tile's lifetime.
    Native calls violating it raise before changing weights or random state.
    """

    policy: HiddenStatePolicy = HiddenStatePolicy.EAGER
    checkpoint_format: str = "dense"
    forbidden_operations: Tuple[str, ...] = ()

    def apply(self, device_parameter: Any) -> None:
        """Validate and apply the policy before native device construction."""
        operations = {"decay": 1, "diffusion": 2, "drift": 4, "reset": 8}
        if not isinstance(self.policy, HiddenStatePolicy):
            raise ValueError("policy must be a HiddenStatePolicy")
        if self.checkpoint_format not in ("dense", "compact"):
            raise ValueError("checkpoint_format must be dense or compact")
        if any(operation not in operations for operation in self.forbidden_operations):
            raise ValueError("Unknown forbidden hidden-state operation")
        if self.forbidden_operations and (
            self.policy != HiddenStatePolicy.AUTO or self.checkpoint_format != "compact"
        ):
            raise ValueError("Forbidden operations require AUTO and compact checkpoints")
        if self.policy == HiddenStatePolicy.AUTO or self.checkpoint_format == "compact":
            supported = (
                "ConstantStepResistiveDeviceParameter",
                "LinearStepResistiveDeviceParameter",
            )
            if type(device_parameter).__name__ not in supported:
                raise ValueError("Hidden-state policies support only ConstantStep and LinearStep")
        if self.policy == HiddenStatePolicy.AUTO:
            device_parameter.lazy_hidden_state = True
            device_parameter.forbidden_operations = sum(
                operations[operation] for operation in set(self.forbidden_operations)
            )
