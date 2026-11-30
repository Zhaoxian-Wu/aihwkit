# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Run a device probe with the simulator's PyTorch libraries loaded."""

from importlib import import_module, util
from pathlib import Path
import sys


def main() -> None:
    """Publish the probe's generated header after successful calibration."""
    module_name, probe_file, header_file = sys.argv[1:]
    probe_path = Path(probe_file)
    output_path = Path(header_file)
    # Load the same dependency stack that the simulator uses at import.
    import_module("torch")
    spec = util.spec_from_file_location(module_name, probe_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import CUDA calibration probe {probe_path}")
    probe = util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    contents = probe.calibrate()
    temporary_path = output_path.with_suffix(".tmp")
    temporary_path.write_text(contents, encoding="utf-8")
    temporary_path.replace(output_path)


if __name__ == "__main__":
    main()
