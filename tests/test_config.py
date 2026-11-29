from pathlib import Path

import yaml


def test_params_file_exists():
    params_path = Path(__file__).resolve().parents[1] / "params.yaml"
    assert params_path.exists()


def test_params_yaml_is_valid():
    params_path = Path(__file__).resolve().parents[1] / "params.yaml"

    with open(params_path, "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    assert isinstance(params, dict)
    assert "data" in params


def test_required_data_paths_exist_in_config():
    params_path = Path(__file__).resolve().parents[1] / "params.yaml"

    with open(params_path, "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    assert "train_path" in params["data"]
    assert "later_path" in params["data"]
    assert "holdout_path" in params["data"]
