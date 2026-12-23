"""Time SketchBoost stages during the serial benchmark fit."""

from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

import cupy as cp

from py_boost.gpu import tree, utils
from py_boost.sampling.bagging import BaseSampler


SPLIT_SEARCH_STAGES = ("gradient_histograms", "count_histograms", "split_scoring")


@contextmanager
def profile_sketchboost_stages(model):
    """Record disjoint ranges on the current CUDA stream without per-stage waits."""
    samples = []
    totals = Counter()
    rounds = defaultdict(Counter)

    def stamp():
        event = cp.cuda.Event()
        event.record()
        return event

    def collect_samples():
        for stage, index, begin, end in samples:
            elapsed = float(cp.cuda.get_elapsed_time(begin, end))
            totals[stage] += elapsed
            if index is not None:
                rounds[index][stage] += elapsed

        samples.clear()

    def summarize(fit_seconds):
        # The benchmark synchronizes the stream at the end of fit.
        collect_samples()
        fit_ms = fit_seconds * 1000
        split_ms = sum(totals[stage] for stage in SPLIT_SEARCH_STAGES)
        return {
            "fit_ms": fit_ms,
            "stage_ms": dict(totals),
            "unattributed_fit_ms": fit_ms - sum(totals.values()),
            "split_search_ms": split_ms,
            "split_search_fraction_of_fit": split_ms / fit_ms,
            "rounds": [
                {"iteration": index + 1, **stages}
                for index, stages in sorted(rounds.items())
            ],
        }

    with ExitStack() as patches:
        def time_call(owner, name, stage, *, fit_level=False, after_append=False):
            original = getattr(owner, name)

            @wraps(original)
            def timed(*args, **kwargs):
                index = None if fit_level else len(model.models) - int(after_append)
                if stage == "before_iteration" and len(samples) >= 8192:
                    # Release completed event pairs during long early-stopped fits.
                    samples[-1][-1].synchronize()
                    collect_samples()
                begin = stamp()
                result = original(*args, **kwargs)
                samples.append((stage, index, begin, stamp()))
                return result

            patches.enter_context(patch.object(owner, name, timed))

        time_call(model, "quantize", "quantization", fit_level=True)
        time_call(model, "_create_build_info", "fit_setup", fit_level=True)
        time_call(BaseSampler, "__call__", "sampling_indexers")
        time_call(tree.DepthwiseTreeBuilder, "_rank_features", "feature_ranking")
        sketch = model.params["multioutput_sketch"]
        if sketch is not None:
            method = "sample_with_indices" if hasattr(sketch, "sample_with_indices") else "__call__"
            time_call(type(sketch), method, "output_sketch")
        time_call(utils, "histogram", "gradient_histograms")
        time_call(utils, "count_histogram", "count_histograms")
        time_call(utils, "make_split", "route_objects")
        time_call(tree, "calc_node_values", "leaf_values")
        time_call(tree.Tree, "reformat", "tree_formatting", after_append=True)

        calc_loss = utils.calc_loss
        get_cpu_splitters = utils.get_cpu_splitters
        scoring_start = None

        @wraps(calc_loss)
        def start_scoring(*args, **kwargs):
            nonlocal scoring_start
            scoring_start = stamp()
            return calc_loss(*args, **kwargs)

        @wraps(get_cpu_splitters)
        def finish_scoring(*args, **kwargs):
            result = get_cpu_splitters(*args, **kwargs)
            samples.append(("split_scoring", len(model.models), scoring_start, stamp()))
            return result

        # Include the output reduction, candidate selection and minimum-gain filter.
        patches.enter_context(patch.object(utils, "calc_loss", start_scoring))
        patches.enter_context(patch.object(utils, "get_cpu_splitters", finish_scoring))

        fit = model._fit

        @wraps(fit)
        def fit_with_initialized_model(builder, build_info):
            time_call(type(model.loss), "__call__", "derivatives")
            time_call(model.callbacks, "before_iteration", "before_iteration")
            time_call(model.callbacks, "after_iteration", "evaluation", after_append=True)
            return fit(builder, build_info)

        patches.enter_context(patch.object(model, "_fit", fit_with_initialized_model))
        yield summarize
