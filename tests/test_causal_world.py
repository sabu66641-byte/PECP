import pytest

from pecp.causal_world import CausalObservation, CausalWorldModel


def make_observation(index):
    x=float(index)
    y=1.0+2.0*x
    return CausalObservation(
        observation_id=f"do-x-{index}",
        values={"x":x,"y":y},
        interventions={"x":x},
        source_ref=f"experiment:{index}",
        environment_id="controlled-lab",
        randomized=True,
    )


def test_interventional_scm_fits_effect_and_computes_counterfactual(tmp_path):
    model=CausalWorldModel({"x":(),"y":("x",)},minimum_interventions_per_parent=3)
    for value in range(-5,6):
        model.add_observation(make_observation(value))
    equation=model.fit()["y"]
    assert equation.coefficients["x"]==pytest.approx(2.0,abs=1e-5)
    assert equation.intercept==pytest.approx(1.0,abs=1e-5)
    effect=model.counterfactual({"x":1.0},cause="x",value=3.0,target="y")
    assert effect.baseline==pytest.approx(3.0,abs=1e-5)
    assert effect.counterfactual==pytest.approx(7.0,abs=1e-5)
    assert effect.effect==pytest.approx(4.0,abs=1e-5)
    assert effect.evidence_class=="interventional_model_based_counterfactual"

    path=tmp_path/"world.json"
    model.save(path)
    loaded=CausalWorldModel.load(path)
    assert loaded.predict({"x":2.0})["y"]==pytest.approx(5.0,abs=1e-5)


def test_observational_correlation_is_not_accepted_as_interventional_evidence():
    model=CausalWorldModel({"x":(),"y":("x",)},minimum_interventions_per_parent=2)
    for i in range(5):
        model.add_observation(CausalObservation(
            f"obs-{i}",{"x":float(i),"y":2.0*float(i)},{},
            f"source:{i}","observational",False,
        ))
    with pytest.raises(ValueError,match="insufficient randomized interventions"):
        model.fit()


def test_causal_graph_must_be_acyclic():
    with pytest.raises(ValueError,match="acyclic"):
        CausalWorldModel({"a":("b",),"b":("a",)})
