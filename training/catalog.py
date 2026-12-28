"""The installed training templates (FR-079a, DC-7). Importing this does not load PyTorch."""

from typing import Any

# Builds the network from a researcher's design, which comes with the job as data.
OWN_DESIGN = "own-design"
TEMPLATES = {"text-embedding-bag": "1.0", "text-cnn": "1.0", OWN_DESIGN: "1.0"}

SPLIT_SEED = 42
TRAINING_SHARE = 0.8

BOUNDS = {
    "epochs": (1, 20),
    "rounds": (1, 10),
    "localEpochs": (1, 5),
    "learningRate": (0.0001, 0.1),
    "batchSize": (8, 128),
}
C2D_PARAMETERS = ("epochs", "learningRate", "batchSize")
FL_PARAMETERS = ("rounds", "localEpochs", "learningRate", "batchSize")


def problem_with(
    template_id: str, parameters: dict[str, Any], names: tuple[str, ...]
) -> str | None:
    """Why this node or server does not accept the settings, or None."""
    if template_id not in TEMPLATES:
        return "The training template is not installed"
    if set(parameters) != set(names):
        return "The training settings do not match the training mode"
    for name in names:
        low, high = BOUNDS[name]
        value = parameters[name]
        if isinstance(value, bool) or not isinstance(value, int | float):
            return f"The setting {name} is not a number"
        if not low <= value <= high or (name != "learningRate" and value != int(value)):
            return f"The setting {name} is outside the limits of the template"
    return None
