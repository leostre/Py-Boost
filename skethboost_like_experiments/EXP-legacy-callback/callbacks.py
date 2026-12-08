"""Experimental legacy scheduling on the corrected row/output SketchDecision API."""

import cupy as cp

from py_boost.gpu.accumulation.history_callback import WeightedHistorySampling


class LegacyGate(WeightedHistorySampling):
    """Apply the historical scalar gate while retaining the current weight history."""

    def before_train(self, build_info):
        super().before_train(build_info)
        self.delta_mass_ema = 0.0

    def before_iteration(self, build_info):
        self._curr_iteration = build_info["num_iter"] + 1
        train = build_info["data"]["train"]
        self.curr_grad_norms = cp.linalg.norm(train["grad"], axis=1)
        self.curr_hess_norms = cp.linalg.norm(train["hess"], axis=1)
        self.reference_grad_history = self.grad_history
        self.reference_hess_history = self.hess_history
        ratio = None
        if self.prev_grad_norms is not None:
            mass = cp.linalg.norm(self.curr_grad_norms - self.prev_grad_norms, ord=1)
            ratio = float(mass / (self.delta_mass_ema + self.eps))
            alpha = self.smoothing_alpha
            self.delta_mass_ema = alpha * self.delta_mass_ema + (1 - alpha) * mass

        self.current_volatility = ratio
        self._stable_regime = ratio is not None and ratio < self.stabilization_threshold
        self.use_approximation = self._stable_regime
        self.scheduler_trace.append(dict(iteration=self._curr_iteration,
                                         scheduler_signal=ratio, stable_regime=self._stable_regime))
        self._update_history()


class LegacyCallback(LegacyGate):
    """Also restore signed norm-change histories and their historical read timing."""

    def _update_history(self):
        if self.prev_grad_norms is None:
            self.grad_history = cp.zeros_like(self.curr_grad_norms)
            self.hess_history = cp.zeros_like(self.curr_hess_norms)
        else:
            alpha = self.smoothing_alpha
            self.grad_history = (alpha * self.grad_history
                                 + (1 - alpha) * (self.curr_grad_norms - self.prev_grad_norms))
            self.hess_history = (alpha * self.hess_history
                                 + (1 - alpha) * (self.curr_hess_norms - self.prev_hess_norms))

        self.prev_grad_norms = self.curr_grad_norms
        self.prev_hess_norms = self.curr_hess_norms
        # The historical callback read the just-updated buffers when ranking splits.
        self.reference_grad_history = self.grad_history
        self.reference_hess_history = self.hess_history
