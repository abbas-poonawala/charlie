from types import SimpleNamespace
import importlib.util
from pathlib import Path
import numpy as np

MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "path" / "physical_association.py"
spec = importlib.util.spec_from_file_location("physical_association", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class _Geo:
    def __init__(self, position, velocity):
        self.position = SimpleNamespace(km=position)
        self.velocity = SimpleNamespace(km_per_s=velocity)


class _Sat:
    def __init__(self, a_km, ecc, inc_deg, position, velocity):
        mean_motion = (module.MU_EARTH / a_km**3) ** 0.5 * 60
        self.model = SimpleNamespace(
            no_kozai=mean_motion,
            ecco=ecc,
            inclo=np.radians(inc_deg),
        )
        self._position = np.asarray(position, dtype=float)
        self._velocity = np.asarray(velocity, dtype=float)

    def at(self, times):
        n = len(np.atleast_1d(times.tt))
        return _Geo(
            np.repeat(self._position[:, None], n, axis=1),
            np.repeat(self._velocity[:, None], n, axis=1),
        )


class _Timescale:
    def now(self):
        return SimpleNamespace(tt=2450000.0)

    def tt_jd(self, values):
        return SimpleNamespace(tt=np.asarray(values, dtype=float))


def test_co_located_objects_are_associated():
    target = _Sat(6790.0, 0.0010, 51.60, [6790, 0, 0], [0, 7.60, 0])
    module_tle = _Sat(6790.2, 0.0011, 51.70, [6792, 1, 0], [0, 7.601, 0])
    assert module.is_co_located_association(target, module_tle, _Timescale())


def test_distinct_object_is_not_associated():
    target = _Sat(6790.0, 0.0010, 51.60, [6790, 0, 0], [0, 7.60, 0])
    other = _Sat(6805.0, 0.0010, 51.60, [6805, 50, 0], [0, 7.60, 0])
    assert not module.is_co_located_association(target, other, _Timescale())
