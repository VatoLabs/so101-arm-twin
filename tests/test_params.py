# The packaged parameter files load and have the fit's structure. No network, no physics.
import numpy as np

from so101_arm_twin import model


def test_generic_is_the_fit_start():
    g = model.generic()
    assert set(g["values"]) == set(model.FREE) and g["timestep"] == 0.005
    P = model.per_joint(np.zeros(30))
    assert set(P) == set(model.ARM) and all(P[j] == g["values"] for j in model.ARM)
    assert len(model.names()) == 30 and all(len(b) == 30 for b in model.bounds())


def test_leave_one_arm_out_sets():
    arms = model.generic_loao()["arms"]
    assert len(arms) == 10
    for P in arms.values():
        assert set(P["per_joint"]) == set(model.ARM)
        assert all(set(v) == set(model.FREE) for v in P["per_joint"].values())
