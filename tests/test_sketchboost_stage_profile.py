from types import SimpleNamespace

import pytest

from experiments.core import sketchboost_stage_profile as profiler


@pytest.mark.parametrize("with_sketch", [False, True])
def test_stage_profile_counts_scoring_between_calls_and_groups_rounds(monkeypatch, with_sketch):
    now_ms = 0

    def work(*args):
        nonlocal now_ms
        now_ms += 1

    class Event:
        def record(self):
            self.ms = now_ms

    class Sketch:
        __call__ = work

    class Loss:
        __call__ = work

    monkeypatch.setattr(profiler.cp.cuda, "Event", Event)
    monkeypatch.setattr(profiler.cp.cuda, "get_elapsed_time", lambda a, b: b.ms - a.ms)
    for name in ("histogram", "count_histogram", "calc_loss", "get_cpu_splitters", "make_split"):
        monkeypatch.setattr(profiler.utils, name, work)
    monkeypatch.setattr(profiler.tree, "calc_node_values", work)
    monkeypatch.setattr(profiler.tree.Tree, "reformat", work)
    monkeypatch.setattr(profiler.tree.DepthwiseTreeBuilder, "_rank_features", work)
    monkeypatch.setattr(profiler.BaseSampler, "__call__", work)
    sampler = profiler.BaseSampler(0.5)
    sketch = Sketch() if with_sketch else None
    model = SimpleNamespace(
        params={"multioutput_sketch": sketch},
        quantize=work,
        _create_build_info=work,
        callbacks=SimpleNamespace(before_iteration=work, after_iteration=work),
        loss=Loss(),
        models=[],
    )

    def fit(builder, build_info):
        for _ in range(2):
            model.loss()
            model.callbacks.before_iteration()
            sampler()
            if sketch is not None:
                sketch()
            profiler.tree.DepthwiseTreeBuilder._rank_features()
            for _ in range(2):
                profiler.utils.histogram()
                profiler.utils.count_histogram()
                profiler.utils.calc_loss()
                work()  # Output reduction and candidate selection between calls.
                profiler.utils.get_cpu_splitters()
                profiler.utils.make_split()
            profiler.tree.calc_node_values()
            work()  # Ensemble update has no dedicated range.
            model.models.append(None)
            model.callbacks.after_iteration()
            profiler.tree.Tree.reformat()

    model._fit = fit
    with profiler.profile_sketchboost_stages(model) as summarize:
        model.quantize()
        model._create_build_info()
        model._fit(None, None)

    profile = summarize(now_ms / 1000)
    assert profile["split_search_ms"] == 20
    assert profile["split_search_fraction_of_fit"] == pytest.approx(20 / now_ms)
    assert profile["unattributed_fit_ms"] == 2
    assert profile["stage_ms"]["quantization"] == 1
    assert profile["stage_ms"]["sampling_indexers"] == 2
    assert profile["stage_ms"]["feature_ranking"] == 2
    assert ("output_sketch" in profile["stage_ms"]) is with_sketch
    assert [row["iteration"] for row in profile["rounds"]] == [1, 2]
    assert [row["split_scoring"] for row in profile["rounds"]] == [6, 6]
    assert [row["evaluation"] for row in profile["rounds"]] == [1, 1]
    assert model._fit is fit
    assert profiler.utils.calc_loss is work
