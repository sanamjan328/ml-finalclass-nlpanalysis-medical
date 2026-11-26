"""Typed configuration. Every script loads these objects instead of reading YAML itself."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rexerr.utils.io import canonical_hash, config_path, load_yaml, project_root


def _require(mapping: dict[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise KeyError(f"{where} is missing '{key}'")
    return mapping[key]


def _as_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


@dataclass(frozen=True)
class RuntimeConfig:
    seed: int
    n_seeds: int
    n_jobs: int
    fast: bool

    def active_n_seeds(self, fast_n_seeds: int) -> int:
        """Paper seed count, or the smaller fast count when ``runtime.fast`` is set."""
        return fast_n_seeds if self.fast else self.n_seeds


@dataclass(frozen=True)
class PathsConfig:
    dataset_root: Path
    sentence_dir: Path
    report_dir: Path
    clinician_review: Path
    interim_dir: Path
    processed_dir: Path
    results_dir: Path
    reports_dir: Path
    figures_dir: Path

    def sentence_file(self, split: str, names: dict[str, str]) -> Path:
        if split not in names:
            raise KeyError(f"No sentence file configured for split '{split}'")
        return self.sentence_dir / names[split]


@dataclass(frozen=True)
class LabelsConfig:
    unchanged: int
    erroneous: int
    neutral: int
    names: dict[int, str]
    omission_label: int
    not_applicable_type: str


@dataclass(frozen=True)
class ColumnsConfig:
    dicom_id: str
    study_id: str
    subject_id: str
    original_sentence: str
    error_sentence: str
    error_present: str
    error_type: str
    text: str
    group: str


@dataclass(frozen=True)
class CVConfig:
    splitter: str
    n_splits: int
    shuffle: bool


@dataclass(frozen=True)
class BaseConfig:
    root: Path
    project_name: str
    runtime: RuntimeConfig
    paths: PathsConfig
    files: dict[str, dict[str, str]]
    columns: ColumnsConfig
    labels: LabelsConfig
    error_types: tuple[str, ...]
    cv: CVConfig
    tasks: dict[str, str]
    source: dict[str, Any]

    @property
    def config_hash(self) -> str:
        return canonical_hash(self.source)


@dataclass(frozen=True)
class RQ1Config:
    preprocess: dict[str, Any]
    min_df: int
    sublinear_tf: bool
    views: dict[str, Any]
    hypotheses: dict[str, Any]
    evaluation: dict[str, Any]
    source: dict[str, Any]

    def bootstrap_resamples(self, fast: bool) -> int:
        key = "fast_bootstrap_resamples" if fast else "bootstrap_resamples"
        return int(self.evaluation[key])


@dataclass(frozen=True)
class RQ2Config:
    chi2_k: tuple[int, ...]
    fitness: dict[str, Any]
    initialization: dict[str, Any]
    transfer: dict[str, Any]
    n_agents: int
    n_iterations: int
    n_evaluations: int
    n_seeds: int
    fast_n_seeds: int
    random_search: dict[str, Any]
    baselines: tuple[str, ...]
    tolerance_pp: float
    alpha: float
    source: dict[str, Any]


@dataclass(frozen=True)
class RQ3Config:
    n_trials: int
    fast_n_trials: int
    direction: str
    metric: str
    tolerance_pp: float
    classifiers: dict[str, Any]
    references: tuple[str, ...]
    source: dict[str, Any]

    def active_n_trials(self, fast: bool) -> int:
        return self.fast_n_trials if fast else self.n_trials


def _runtime(raw: dict[str, Any]) -> RuntimeConfig:
    block = _require(raw, "runtime", "base.yaml")
    return RuntimeConfig(
        seed=int(block["seed"]),
        n_seeds=int(block["n_seeds"]),
        n_jobs=int(block["n_jobs"]),
        fast=bool(block["fast"]),
    )


def _paths(root: Path, raw: dict[str, Any]) -> PathsConfig:
    block = _require(raw, "paths", "base.yaml")
    return PathsConfig(
        dataset_root=_as_path(root, block["dataset_root"]),
        sentence_dir=_as_path(root, block["sentence_dir"]),
        report_dir=_as_path(root, block["report_dir"]),
        clinician_review=_as_path(root, block["clinician_review"]),
        interim_dir=_as_path(root, block["interim_dir"]),
        processed_dir=_as_path(root, block["processed_dir"]),
        results_dir=_as_path(root, block["results_dir"]),
        reports_dir=_as_path(root, block["reports_dir"]),
        figures_dir=_as_path(root, block["figures_dir"]),
    )


def _labels(raw: dict[str, Any]) -> LabelsConfig:
    block = _require(raw, "labels", "base.yaml")
    names = {int(key): str(value) for key, value in block["names"].items()}
    expected = {int(block["unchanged"]), int(block["erroneous"]), int(block["neutral"])}
    if set(names) != expected:
        raise ValueError("labels.names must cover unchanged, erroneous, and neutral")
    return LabelsConfig(
        unchanged=int(block["unchanged"]),
        erroneous=int(block["erroneous"]),
        neutral=int(block["neutral"]),
        names=names,
        omission_label=int(block["omission_label"]),
        not_applicable_type=str(block["not_applicable_type"]),
    )


def _columns(raw: dict[str, Any]) -> ColumnsConfig:
    block = _require(raw, "columns", "base.yaml")
    return ColumnsConfig(
        dicom_id=str(block["dicom_id"]),
        study_id=str(block["study_id"]),
        subject_id=str(block["subject_id"]),
        original_sentence=str(block["original_sentence"]),
        error_sentence=str(block["error_sentence"]),
        error_present=str(block["error_present"]),
        error_type=str(block["error_type"]),
        text=str(block["text"]),
        group=str(block["group"]),
    )


def load_base(root: Path | None = None) -> BaseConfig:
    """Load ``configs/base.yaml`` and check that the dataset paths exist."""
    root = (root or project_root()).resolve()
    source = load_yaml(config_path("base", root))
    paths = _paths(root, source)
    missing = [
        name
        for name, path in (
            ("sentence_dir", paths.sentence_dir),
            ("clinician_review", paths.clinician_review),
        )
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Dataset paths missing: " + ", ".join(missing) + f". Looked under {root}."
        )
    files = _require(source, "files", "base.yaml")
    cv_raw = _require(source, "cv", "base.yaml")
    if cv_raw["splitter"] != "StratifiedGroupKFold":
        raise ValueError("cv.splitter must be StratifiedGroupKFold")
    error_types = tuple(str(item) for item in _require(source, "error_types", "base.yaml"))
    if len(error_types) != len(set(error_types)):
        raise ValueError("error_types contains a duplicate")
    return BaseConfig(
        root=root,
        project_name=str(source["project"]["name"]),
        runtime=_runtime(source),
        paths=paths,
        files={split: dict(names) for split, names in files.items()},
        columns=_columns(source),
        labels=_labels(source),
        error_types=error_types,
        cv=CVConfig(
            splitter=str(cv_raw["splitter"]),
            n_splits=int(cv_raw["n_splits"]),
            shuffle=bool(cv_raw["shuffle"]),
        ),
        tasks={str(key): str(value) for key, value in source["tasks"].items()},
        source=source,
    )


def load_rq1(root: Path | None = None) -> RQ1Config:
    """Load the representation config. Stop-word removal and stemming stay off."""
    root = root or project_root()
    source = load_yaml(config_path("rq1_views", root))
    preprocess = source["preprocess"]
    if preprocess.get("remove_stopwords") or preprocess.get("stem"):
        raise ValueError("RQ1 preprocess must keep stop words and must not stem")
    views = source["views"]
    if set(views) != {"A", "B", "C"}:
        raise ValueError("RQ1 views must be exactly A, B, and C")
    if list(views["A"]["ngram_range"]) != [2, 5]:
        raise ValueError("View A n-gram range is frozen at 2–5")
    if list(views["B"]["ngram_range"]) != [1, 3]:
        raise ValueError("View B n-gram range is frozen at 1–3")
    if views["C"]["union"] != ["A", "B"]:
        raise ValueError("View C must be the union of A and B")
    return RQ1Config(
        preprocess=preprocess,
        min_df=int(source["min_df"]),
        sublinear_tf=bool(source["sublinear_tf"]),
        views=views,
        hypotheses=source["hypotheses"],
        evaluation=source["evaluation"],
        source=source,
    )


def load_rq2(root: Path | None = None) -> RQ2Config:
    """Load the feature-selection config and check the 600-evaluation budget."""
    root = root or project_root()
    source = load_yaml(config_path("rq2_selection", root))
    budget = source["budget"]
    n_agents = int(budget["n_agents"])
    n_iterations = int(budget["n_iterations"])
    n_evaluations = int(budget["n_evaluations"])
    if n_agents * n_iterations != n_evaluations:
        raise ValueError(
            f"RQ2 budget {n_agents} × {n_iterations} must equal {n_evaluations} evaluations"
        )
    if int(source["random_search"]["n_masks"]) != n_evaluations:
        raise ValueError("Random search must use the same evaluation budget as BPSO and GWO")
    fitness = source["fitness"]
    weight_sum = float(fitness["macro_f1_weight"]) + float(fitness["sparsity_weight"])
    if abs(weight_sum - 1.0) > 1e-9:
        raise ValueError("RQ2 fitness weights must sum to 1")
    if float(fitness["max_feature_fraction"]) != 0.10:
        raise ValueError("RQ2 max feature fraction is fixed at 0.10")
    if float(source["transfer"]["prior"]) != float(source["initialization"]["bit_probability"]):
        raise ValueError("The sigmoid prior must equal the initialization bit probability")
    return RQ2Config(
        chi2_k=tuple(int(k) for k in source["chi2"]["k_values"]),
        fitness=fitness,
        initialization=source["initialization"],
        transfer=source["transfer"],
        n_agents=n_agents,
        n_iterations=n_iterations,
        n_evaluations=n_evaluations,
        n_seeds=int(source["runs"]["n_seeds"]),
        fast_n_seeds=int(source["runs"]["fast_n_seeds"]),
        random_search=source["random_search"],
        baselines=tuple(source["baselines"]),
        tolerance_pp=float(source["tolerance_pp"]),
        alpha=float(source["alpha"]),
        source=source,
    )


def load_rq3(root: Path | None = None) -> RQ3Config:
    """Load classifier search spaces. LightGBM must stay off the full vocabulary."""
    root = root or project_root()
    source = load_yaml(config_path("rq3_classifiers", root))
    classifiers = source["classifiers"]
    required = {"linear_svc", "logistic_l1", "logistic_l2", "complement_nb", "lgbm"}
    if set(classifiers) != required:
        raise ValueError(f"RQ3 classifiers must be {sorted(required)}")
    if classifiers["lgbm"].get("full_vocabulary", True):
        raise ValueError("LightGBM must not be fit on the full vocabulary")
    optuna = source["optuna"]
    return RQ3Config(
        n_trials=int(optuna["n_trials"]),
        fast_n_trials=int(optuna["fast_n_trials"]),
        direction=str(optuna["direction"]),
        metric=str(optuna["metric"]),
        tolerance_pp=float(source["tolerance_pp"]),
        classifiers=classifiers,
        references=tuple(source["references"]),
        source=source,
    )
