"""Tests target leakage, patient partitions, statistical correctness and safeguards."""
import json
from pathlib import Path
import numpy as np
import pytest
from scipy.stats import hypergeom
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from brca_fusion.data import patient_split
from brca_fusion.models import OmicsPreprocessor, fused_probability, make_model, fit_model
from brca_fusion.experiment import metric, bootstrap_indices
from brca_fusion.utils import bh_adjust, ora, checked_write


@pytest.fixture
def training_data():
    rng = np.random.default_rng(11)
    y = np.repeat([0, 1], 15)
    x = rng.normal(size=(30, 8))
    x[:, 0] = y * 10 + rng.normal(scale=.1, size=30)
    x[:, 4] = y * 4 + rng.normal(scale=.1, size=30)
    return x, y


def test_partition_is_disjoint_complete_stratified_and_reproducible():
    y = np.array([0] * 640 + [1] * 146)
    splits = patient_split(y)
    assert [len(v) for v in splits.values()] == [471, 157, 158]
    assert len(set(np.concatenate(list(splits.values())))) == len(y)
    for name in splits:
        np.testing.assert_array_equal(splits[name], patient_split(y)[name])
        assert abs(y[splits[name]].mean() - y.mean()) < .01


def test_scaling_and_selection_never_refit_on_extreme_validation(training_data):
    x, y = training_data
    pre = OmicsPreprocessor((4, 4), ("mRNA", "RPPA"), k=1).fit(x, y)
    assert set(pre.selected_indices_) == {0, 4}
    fitted_means = [b[-2].mean_.copy() for b in pre.blocks_]
    training_transformed = pre.transform(x).copy()
    extreme = x + 1e6
    pre.transform(extreme)
    for block, original in zip(pre.blocks_, fitted_means):
        np.testing.assert_array_equal(block[-2].mean_, original)
    np.testing.assert_array_equal(pre.transform(x), training_transformed)
    assert pre.fit_row_count_ == len(x)


def test_missing_feature_policy_is_learned_only_on_train(training_data):
    x, y = training_data
    x[:9, 1] = np.nan  # 30% missing: should be excluded, regardless of test values.
    pre = OmicsPreprocessor((8,), ("mRNA",), k=8).fit(x, y)
    assert 1 not in pre.selected_indices_
    test = np.nan_to_num(x, nan=98765.)
    assert pre.transform(test).shape[1] == 7


def test_mutation_prevalence_is_learned_only_on_train():
    y = np.array([0] * 10 + [1] * 10)
    x = np.zeros((20, 3))
    x[10:15, 0] = 1
    x[:2, 1] = 1  # Below 3 training patients.
    x[:, 2] = 1   # No reference patients.
    pre = OmicsPreprocessor((3,), ("mutation",), k=3).fit(x, y)
    np.testing.assert_array_equal(pre.selected_indices_, [0])


@pytest.mark.parametrize("kind,config", [("lr", {"k": 2, "C": .1}), ("xgb", {"k": 2, "max_depth": 2, "n_estimators": 10})])
def test_real_classifier_probability_order_and_normalization(training_data, kind, config):
    x, y = training_data
    model = fit_model(make_model([4, 4], ["mRNA", "RPPA"], kind, config), x, y, kind)
    assert list(model.classes_) == [0, 1]
    np.testing.assert_allclose(model.predict_proba(x).sum(axis=1), 1, atol=1e-7)
    assert (model.predict(x) == y).mean() > .8


def test_metrics_match_sklearn_even_with_zero_minority_predictions():
    y, pred = np.array([0] * 12 + [1] * 3), np.array([0] * 15)
    scores = metric(y, pred)
    assert scores["accuracy"] == accuracy_score(y, pred)
    assert scores["macro_f1"] == f1_score(y, pred, average="macro", zero_division=0)
    assert scores["balanced_accuracy"] == balanced_accuracy_score(y, pred)
    assert scores["weighted_f1"] == f1_score(y, pred, average="weighted", zero_division=0)


def test_bootstrap_preserves_class_counts_and_pairs():
    y = np.array([0] * 30 + [1] * 7)
    a, b = bootstrap_indices(y, 10, 17), bootstrap_indices(y, 10, 17)
    for x, z in zip(a, b):
        np.testing.assert_array_equal(x, z)
        np.testing.assert_array_equal(np.bincount(y[x]), [30, 7])


def test_bh_known_example():
    np.testing.assert_allclose(bh_adjust([.01, .04, .03, .20]), [.04, .05333333333333334, .05333333333333334, .20])


def test_ora_uses_panel_background_and_zero_overlap_in_bh():
    background = set("ABCDEFGHIJKLMNO")
    frame = ora(set("ABCD"), background, {"matched": set("ABCDE"), "zero": set("FGHIJ"), "outside": set("PQRST")})
    assert len(frame) == 2
    matched = frame.set_index("pathway").loc["matched"]
    assert matched.p_value == hypergeom.sf(3, 15, 5, 4)
    assert matched.fdr_bh == min(1, 2 * matched.p_value)
    assert frame.set_index("pathway").loc["zero", "p_value"] == 1


def test_probability_fusion_has_correct_weighted_mean():
    a, b = np.array([[.8, .2]]), np.array([[.2, .8]])
    np.testing.assert_allclose(fused_probability([a, b], [3, 1]), [[.65, .35]])


@pytest.mark.parametrize("weights", [[-1, 2], [0, 0], [1]])
def test_invalid_weights_fail(weights):
    with pytest.raises(ValueError):
        fused_probability([np.array([[.8, .2]]), np.array([[.2, .8]])], weights)


def test_different_existing_data_is_preserved(tmp_path):
    path = tmp_path / "retained.txt"
    checked_write(path, b"existing data")
    with pytest.raises(RuntimeError, match="overwrite"):
        checked_write(path, b"different data")
    assert path.read_bytes() == b"existing data"


def test_feature_shape_mismatch_fails(training_data):
    x, y = training_data
    pre = OmicsPreprocessor((8,), ("mRNA",), k=2).fit(x, y)
    with pytest.raises(ValueError, match="Feature count"):
        pre.transform(x[:, :-1])


def test_configuration_matches_executable_protocol():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "configs/tcga_brca_histology.json").read_text())
    assert config["views"] == ["mRNA", "RPPA", "mutation"]
    assert config["patient_split"] == [.6, .2, .2]
    assert config["primary_metric"] == "macro_f1"
