"""Unit tests for OptunaManager grid suitability (ISSUE-17 fix)."""

import pytest

from nirs4all.optimization.optuna import OptunaManager


class TestGridSearchSuitability:
    """Tests for _is_grid_search_suitable method."""

    @pytest.fixture
    def manager(self):
        return OptunaManager()

    def test_list_params_are_grid_suitable(self, manager):
        params = {"model_params": {"n_components": [1, 2, 3, 4, 5]}}
        assert manager._is_grid_search_suitable(params) is True

    def test_tuple_range_not_grid_suitable(self, manager):
        params = {"model_params": {"n_components": ("int", 1, 30)}}
        assert manager._is_grid_search_suitable(params) is False

    def test_dict_categorical_is_grid_suitable(self, manager):
        """ISSUE-17: dict with type='categorical' should be grid-compatible."""
        params = {"model_params": {
            "method": {"type": "categorical", "choices": ["a", "b", "c"]},
        }}
        assert manager._is_grid_search_suitable(params) is True

    def test_dict_int_not_grid_suitable(self, manager):
        params = {"model_params": {
            "n_components": {"type": "int", "min": 1, "max": 30},
        }}
        assert manager._is_grid_search_suitable(params) is False

    def test_mixed_list_and_dict_categorical_grid_suitable(self, manager):
        params = {"model_params": {
            "n_components": [1, 5, 10],
            "method": {"type": "categorical", "choices": ["a", "b"]},
        }}
        assert manager._is_grid_search_suitable(params) is True

    def test_mixed_list_and_tuple_not_grid_suitable(self, manager):
        params = {"model_params": {
            "n_components": [1, 5, 10],
            "alpha": ("float", 0.01, 1.0),
        }}
        assert manager._is_grid_search_suitable(params) is False

    def test_empty_params_not_grid_suitable(self, manager):
        params = {"model_params": {}}
        assert manager._is_grid_search_suitable(params) is False

    def test_range_list_disguised_not_grid_suitable(self, manager):
        """A list like ['int', 1, 30] is a range spec, not categorical."""
        params = {"model_params": {"n_components": ["int", 1, 30]}}
        assert manager._is_grid_search_suitable(params) is False

    def test_sampled_train_param_joins_categorical_grid(self, manager):
        params = {"model_params": {"n_components": [2, 4]}, "train_params": {"batch_size": [8, 16], "epochs": 1}}
        assert manager._is_grid_search_suitable(params) is True

    def test_train_param_range_disables_grid(self, manager):
        params = {"model_params": {"n_components": [2, 4]}, "train_params": {"batch_size": ("int", 8, 16)}}
        assert manager._is_grid_search_suitable(params) is False

class TestCreateGridSearchSpace:
    """Tests for _create_grid_search_space method."""

    @pytest.fixture
    def manager(self):
        return OptunaManager()

    def test_list_params_in_search_space(self, manager):
        params = {"model_params": {"n_components": [1, 5, 10]}}
        space = manager._create_grid_search_space(params)
        assert space == {"n_components": [1, 5, 10]}

    def test_dict_categorical_in_search_space(self, manager):
        """ISSUE-17: dict-categorical should be expanded into search space."""
        params = {"model_params": {
            "method": {"type": "categorical", "choices": ["a", "b", "c"]},
        }}
        space = manager._create_grid_search_space(params)
        assert space == {"method": ["a", "b", "c"]}

    def test_dict_categorical_with_values_key(self, manager):
        params = {"model_params": {
            "method": {"type": "categorical", "values": [1, 2, 3]},
        }}
        space = manager._create_grid_search_space(params)
        assert space == {"method": [1, 2, 3]}

    def test_sampled_train_param_uses_optuna_train_namespace(self, manager):
        params = {"model_params": {"n_components": [2, 4]}, "train_params": {"batch_size": [8, 16], "epochs": 1}}
        assert manager._create_grid_search_space(params) == {"n_components": [2, 4], "train_batch_size": [8, 16]}


@pytest.mark.parametrize("spec", [("int", 1, 3), ["int", 1, 3], (1, 3), {"type": "int", "low": 1, "high": 3}])
def test_explicit_grid_visits_integer_and_training_axes_exactly_once(spec):
    from optuna.samplers import GridSampler

    manager = OptunaManager()
    params = {
        "sampler": "grid", "seed": 17,
        "model_params": {"n_components": spec},
        "train_params": {"epochs": {"type": "int", "min": 2, "max": 4, "step": 2}},
    }
    study = manager._create_study(params)
    assert isinstance(study.sampler, GridSampler)
    visits = []

    def objective(trial):
        model, train = manager.sample_hyperparameters(trial, params)
        visits.append((model["n_components"], train["epochs"]))
        return 0.0

    study.optimize(objective, n_trials=7)
    assert sorted(visits) == [(n, epochs) for n in range(1, 4) for epochs in (2, 4)]
