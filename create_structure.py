from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

folders = [
    "artifacts",
    "config",
    "dataset",
    "models",
    "notebooks",
    "outputs/logs",
    "src/evaluation",
    "src/exceptions",
    "src/features",
    "src/logging",
    "src/models",
    "src/prediction",
    "src/preprocessing",
    "src/utils",
    "tests"
]

for folder in folders:
    (PROJECT_ROOT / folder).mkdir(parents=True, exist_ok=True)

print("Project folder structure created successfully!")