from pathlib import Path
import yaml


def test_params_yaml_is_valid():
    config_path = Path(__file__).resolve().parent.parent / "params.yaml"

    with open(config_path, "r") as file:
        params = yaml.safe_load(file)

    assert params["model"]["n_estimators"] == 200
    assert params["model"]["max_depth"] == 12
    assert params["training"]["test_size"] == 0.2
