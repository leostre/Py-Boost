from inspect import signature
from numbers import Real
import warnings

from py_boost import GradientBoosting
from py_boost.gpu.accumulation.history_callback import GradHessHistory, WeightedHistorySampling


class HistoryBasedBoostingModel(GradientBoosting):
    """Use a history decision for structure search and default to full leaf values."""

    def __init__(self, *, history_subsample=None, subsample=None,
                 multioutput_sketch=WeightedHistorySampling, scheduler_modes=None, **kwargs):
        """Route history_subsample to the sketch factory and subsample to the builder.

        scheduler_modes selects unsigned or signed history for ranking with the scalar change gate.
        Omitting it uses the supplied sketch factory.

        A numeric subsample alone is a deprecated alias for history_subsample.
        With both parameters set, the builder accepts only subsample=1.0.
        """
        if scheduler_modes is not None:
            from py_boost.gpu.accumulation.history_modes import SignedHistory, UnsignedHistory

            modes = {"unsigned": UnsignedHistory, "signed": SignedHistory}
            if scheduler_modes not in modes:
                raise ValueError("scheduler_modes must be 'signed' or 'unsigned'")
            if multioutput_sketch is not WeightedHistorySampling:
                raise ValueError("Specify either scheduler_modes or a custom multioutput_sketch")
            if kwargs.get("scheduler_mode", "current") not in ("current", "gated"):
                raise ValueError("scheduler_modes uses the scalar change gate")
            multioutput_sketch = modes[scheduler_modes]

        if history_subsample is None and isinstance(subsample, Real):
            warnings.warn(
                'Use history_subsample instead of subsample for HASBoost row selection',
                FutureWarning,
                stacklevel=2,
            )
            history_subsample, subsample = subsample, None

        model_parameters = signature(GradientBoosting.__init__).parameters
        boosting_kwargs = {key: value for key, value in kwargs.items() if key in model_parameters}
        if multioutput_sketch is GradHessHistory or multioutput_sketch is WeightedHistorySampling:
            # History diagnostics can use the model seed for their draws.
            sketch_kwargs = {
                key: value for key, value in kwargs.items()
                if key not in model_parameters or key == 'seed'
            }
        else:
            # Third-party factories may also use model settings such as seed.
            sketch_kwargs = dict(kwargs)
        if history_subsample is not None:
            sketch_kwargs['subsample'] = history_subsample
        sketch = multioutput_sketch(**sketch_kwargs)
        if not callable(getattr(sketch, 'make_decision', None)):
            raise TypeError('HistoryBasedBoostingModel requires a sketch with make_decision')

        boosting_kwargs.setdefault('full_leaf_values', True)
        super().__init__(subsample=subsample, multioutput_sketch=sketch, **boosting_kwargs)

        nested_params = sketch_kwargs.get('sketch_params') or {}
        requested_fraction = sketch_kwargs.get('subsample', nested_params.get('subsample', 0.5))
        self.params['history_subsample'] = getattr(sketch, 'subsample', requested_fraction)
        if scheduler_modes is not None:
            self.params["scheduler_modes"] = scheduler_modes
