"""Expand successive model checkpoints without fitting or resampling their folds."""

from __future__ import annotations

from typing import Any

from .public_normalization import normalize_model_steps
from .steps import DagMlSplitStep, FrozenDagMlSplitStep, _is_split_step, _split_pipeline


def _is_model_checkpoint(step: Any) -> bool:
    if not isinstance(step, dict):
        return False
    if "model" in step:
        return True
    if set(step) != {"residual"}:
        return False
    from nirs4all.operators.models.residual import ResidualModel

    operator = step["residual"]
    return isinstance(operator, ResidualModel) or (isinstance(operator, dict) and {"base", "learner"} <= set(operator))


def sequential_model_pipelines(pipeline: Any) -> list[list[Any]] | None:
    """Return each checkpoint's recipe for callers that only need its operators."""
    checkpoints = sequential_model_checkpoints(pipeline)
    return [child for _, child in checkpoints] if checkpoints else None


def sequential_model_checkpoints(pipeline: Any) -> list[tuple[int, list[Any]]] | None:
    """Retain the cumulative non-model prefix at each top-level model checkpoint.

    Models do not transform the input of the following checkpoint. In particular,
    a transform after a model must not be retroactively applied to that model.
    A later splitter replaces the earlier checkpoint's splitter and receives its
    own native FoldSet. Legacy duplicates that later model's four CV test rows
    under the ``final`` label; DAG keeps those CV rows and a real full-train
    REFIT artifact instead. The merge of a duplication branch can feed
    independent terminal estimators. Preserve the entire branch and its nested
    OOF contract.
    """
    if not isinstance(pipeline, list):
        return None
    steps = normalize_model_steps(pipeline)
    from nirs4all.operators.models.meta import MetaModel
    from nirs4all.operators.models.residual import ResidualModel

    from .detect import _merge_branch_steps

    branch_steps = _merge_branch_steps(steps)
    for index, step in enumerate(steps):
        merge = step.get("merge") if isinstance(step, dict) else None
        mixed = isinstance(merge, dict) and {"predictions", "features"} <= merge.keys()
        if not mixed and (merge is None or len(branch_steps) != 1 or index == 0 or steps[index - 1] is not branch_steps[0]):
            continue
        terminals = steps[index + 1:]
        if len(terminals) < 2 or not all(
            isinstance(item, dict)
            and not isinstance(item.get("model"), (MetaModel, ResidualModel))
            and callable(getattr(item.get("model"), "fit", None))
            and callable(getattr(item.get("model"), "predict", None))
            for item in terminals
        ):
            return None
        return [(position, [*steps[:index + 1], terminal]) for position, terminal in enumerate(terminals, index + 2)]

    if any(isinstance(step, dict) and isinstance(step.get("model"), MetaModel) for step in steps):
        # The residual checkpoint after a sequential MetaModel does not consume
        # that MetaModel's predictions: legacy fits it from its own base and
        # original X. Keep the base -> MetaModel pair in one native stacking
        # request, then schedule the independent residual checkpoint separately.
        # Other MetaModel shapes remain intact for the stacking router.
        model_positions = [index for index, step in enumerate(steps) if _is_model_checkpoint(step)]
        meta_positions = [index for index in model_positions if isinstance(steps[index].get("model"), MetaModel)]
        if (
            len(meta_positions) == 1
            and len(model_positions) >= 3
            and meta_positions[0] == model_positions[-2]
            and (
                isinstance(steps[model_positions[-1]].get("model"), ResidualModel)
                or "residual" in steps[model_positions[-1]]
            )
            and all(
                index < model_positions[0]
                for index in range(len(steps))
                if index not in model_positions
            )
            and all(not isinstance(step, dict) or not any(key in step for key in ("branch", "merge", "exclude", "sample_augmentation")) for step in steps)
            and all(
                index == model_positions[-1]
                or index == meta_positions[0]
                or (
                    hasattr(steps[index]["model"], "fit")
                    and hasattr(steps[index]["model"], "predict")
                )
                for index in model_positions
            )
        ):
            meta_prefix = [step for step in steps if not _is_model_checkpoint(step)]
            bases = [steps[index] for index in model_positions[:-2]]
            children = [[*meta_prefix, base] for base in bases]
            children.append([*meta_prefix, *bases, steps[meta_positions[0]]])
            children.append([*meta_prefix, steps[model_positions[-1]]])
            return [(index + 1, child) for index, child in zip(model_positions, children, strict=True)]
        return None
    if any(isinstance(step, dict) and any(key in step for key in ("branch", "merge", "sample_augmentation")) for step in steps):
        return None
    model_positions = [index for index, step in enumerate(steps) if _is_model_checkpoint(step)]
    if len(model_positions) < 2:
        return None
    exclude_positions = [index for index, step in enumerate(steps) if isinstance(step, dict) and "exclude" in step]
    if exclude_positions:
        from .run_backend import _is_chart_step

        # A leading fold-local filter preserves every validation ID. Each
        # model applies its training mask to the same unfiltered partition.
        leading_filter = (
            len(exclude_positions) == 1
            and all(_is_chart_step(step) for step in steps[:exclude_positions[0]])
            and steps[exclude_positions[0]].get("keep_in_oof") is True
        )
        between_models = (
            len(model_positions) == 2
            and len(exclude_positions) == 1
            and model_positions[0] < exclude_positions[0] < model_positions[1]
            and all(
                index == exclude_positions[0] or _is_split_step(step)
                for index, step in enumerate(steps)
                if index not in model_positions
            )
        )
        if not (leading_filter or between_models):
            # Filters see original X. Do not reorder an intervening transform.
            return None
    prefix: list[Any] = []
    children = []
    for step in steps:
        if _is_model_checkpoint(step):
            children.append([*prefix, step])
        else:
            if _is_split_step(step):
                # A later checkpoint's splitter supersedes the earlier one;
                # each public child run owns its own native FoldSet.
                prefix = [earlier for earlier in prefix if not _is_split_step(earlier)]
            prefix.append(step)
    # A final chart still describes the final checkpoint, not an earlier model.
    last_model = max(index for index, step in enumerate(steps) if _is_model_checkpoint(step))
    children[-1].extend(steps[last_model + 1:])
    return [(index + 1, child) for index, child in zip(model_positions, children, strict=True)]


def share_model_folds(pipelines: list[list[Any]], spectro: Any) -> list[list[Any]]:
    """Resolve a shared splitter once, retaining grouping metadata and row IDs.

    Samples with a missing target are held out exactly as each successive run
    holds them out, so the shared folds split the target-observed samples.
    """
    from .target_missing import find_target_missing, isolate_target_missing

    with isolate_target_missing(spectro, find_target_missing(spectro)):
        return _share_model_folds(pipelines, spectro)


def freeze_splitter(splitter: Any, pool: list[int], folds: list[tuple[list[int], list[int]]]) -> FrozenDagMlSplitStep:
    """Keep the original splitter and bind one ordered set of folds to its input rows."""
    wrapper = splitter if isinstance(splitter, DagMlSplitStep) else DagMlSplitStep(splitter=splitter)
    fields = {name: getattr(wrapper, name) for name in DagMlSplitStep.__dataclass_fields__}
    return FrozenDagMlSplitStep(
        **fields, sample_pool=tuple(pool),
        folds=tuple((tuple(train), tuple(validation)) for train, validation in folds),
    )


def _share_model_folds(pipelines: list[list[Any]], spectro: Any) -> list[list[Any]]:
    from nirs4all.pipeline.config.pipeline_config import PipelineConfigs

    from .folds import _build_folds, use_declared_groups
    from .run_backend import _strip_chart_steps, _unwrap_preprocessing_steps

    captured: dict[tuple[int, tuple[int, ...]], FrozenDagMlSplitStep] = {}
    result = []
    # Synthetic rows follow their origin: only observed rows own a fold.
    rows = zip(spectro.index_column("sample", {"partition": "train"}), spectro.index_column("origin", {"partition": "train"}), strict=True)
    pool = [int(sample) for sample, origin in rows if sample == origin]
    for pipeline in pipelines:
        split_steps = [step for step in pipeline if _is_split_step(step)]
        if not split_steps:
            result.append(pipeline)
            continue
        # More than one splitter remains the normal backend's validation concern.
        if len(split_steps) != 1:
            result.append(pipeline)
            continue
        original = split_steps[0]
        # A splitter instance can be explicitly reused after a new transform.
        # Only checkpoints with the same X prefix may reuse the partition.
        geometry = _unwrap_preprocessing_steps(_strip_chart_steps(pipeline))
        _, splitter = _split_pipeline([step for step in geometry if not (isinstance(step, dict) and "exclude" in step and step.get("keep_in_oof") is True)])
        wrapper = use_declared_groups(splitter if isinstance(splitter, DagMlSplitStep) else DagMlSplitStep(splitter=splitter), spectro)
        if any(PipelineConfigs._has_gen_keys(step) for step in wrapper.distance_prefix):
            # Each choice gives other distances, thus other folds: the run of each model computes them.
            result.append(pipeline)
            continue
        key = id(original), tuple(map(id, wrapper.distance_prefix))
        if key not in captured:
            folds = _build_folds(splitter if wrapper.group_by is None else wrapper, spectro, pool, set())
            captured[key] = freeze_splitter(wrapper, pool, folds)
        result.append([captured[key] if step is original else step for step in pipeline])
    return result
