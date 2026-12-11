"""Run IBPSA BOPTEST testcase1's official FMI 2.0 co-simulation on Linux."""
import argparse
import csv
import hashlib
from importlib.metadata import version
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from fmpy import extract, read_model_description
from fmpy.fmi2 import FMU2Slave

SHA256 = "92d68f7c5e908aa07d07bb28188e238ab8dd49b9bb9e57ffab24537d267e2141"
DT = 50
HOUR = 3600
PROFILE = ((4, 0.), (4, 2200.), (3, 0.), (3, -1300.), (4, 0.), (4, 1750.), (2, 0.))


def replay(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA256
    model = read_model_description(str(path))
    refs = {point.name: point.valueReference for point in model.modelVariables}
    outputs = ("TRooAir_y", "mod.souTOut.y", "oveAct_y", "PHeaCoo_y")
    temperatures = [refs[name] for name in outputs]
    points = []
    with TemporaryDirectory() as work:
        extract(str(path), unzipdir=work)
        simulator = FMU2Slave(guid=model.guid, unzipDirectory=work,
                              modelIdentifier=model.coSimulation.modelIdentifier, instanceName="rl_comparison")
        simulator.instantiate()
        try:
            simulator.setupExperiment(startTime=0, stopTime=24 * HOUR, tolerance=1e-7)
            simulator.enterInitializationMode()
            simulator.setBoolean([refs["oveAct_activate"]], [True])
            simulator.setReal([refs["oveAct_u"]], [0.])
            simulator.exitInitializationMode()
            elapsed = 0
            points.append((elapsed, 0., *simulator.getReal(temperatures)))
            for hours, command in PROFILE:
                simulator.setReal([refs["oveAct_u"]], [command])
                for _ in range(hours * HOUR // DT):
                    simulator.doStep(currentCommunicationPoint=elapsed, communicationStepSize=DT)
                    elapsed += DT
                    row = simulator.getReal(temperatures)
                    assert isclose(row[2], command, abs_tol=1e-6)
                    points.append((elapsed, command, *row))
            simulator.terminate()
        finally:
            simulator.freeInstance()
    assert len(points) == 1 + 24 * HOUR // DT
    return points


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fmu", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    result = replay(args.fmu)
    with args.csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("time_s", "command_w", "room_k", "ambient_k", "applied_w", "reference_input_w"))
        writer.writerows(result)
    print(f"FMPy {version('FMPy')} ran {len(result) - 1} independent BOPTEST steps.")

