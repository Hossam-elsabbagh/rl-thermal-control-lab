"""Container entry point that translates SIGTERM to cooperative monitor shutdown."""
import runpy
import signal


def terminate(signum, frame):
    raise KeyboardInterrupt


if __name__=="__main__":
    signal.signal(signal.SIGTERM,terminate)
    try:
        runpy.run_module("thermal_v5.monitor",run_name="__main__")
    except KeyboardInterrupt:
        pass
