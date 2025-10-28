"""
A minimal, well-documented multi-armed bandit playground for A/B testing.

What you get
- A small `Bandit` interface that keeps implementations honest.
- Two algorithms:
  - `EpsilonGreedy`: practical variant with slower decay, an exploration floor,
    optional warm-start, and optional optimistic initialization.
  - `ThompsonSampling`: normal–normal model with known observation precision.
- A `Visualization` helper that renders in notebooks and scripts without fuss.
- A `comparison()` function that runs both algorithms, logs metrics, writes a CSV,
  and shows the learning/comparison plots.

Defaults assume 4 arms with means [1, 2, 3, 4] and Gaussian rewards with unit
variance. This is easy to swap out if your setting differs.
"""
from abc import ABC, abstractmethod
from loguru import logger
from typing import List, Tuple, Optional, Dict, Any
import matplotlib as mpl
import matplotlib.pyplot as plt
import logging

mpl.rcParams['font.family'] = 'DejaVu Sans'
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
try:
    from IPython.display import display as _ipy_display
except Exception:
    _ipy_display = None
import numpy as np
import pandas as pd

__all__ = [
    'Bandit',
    'EpsilonGreedy',
    'ThompsonSampling',
    'Visualization',
    'comparison',
]

class Bandit(ABC):
    """Abstract interface for multi-armed bandit algorithms.

    Keep this surface area unchanged so different policies remain drop-in
    replacements for one another.
    """

    @abstractmethod
    def __init__(self, p: List[float]):
        """Initialize bandit with true arm means.

        Args:
            p: List of true expected rewards per arm.
        """
        pass

    @abstractmethod
    def __repr__(self) -> str:
        """Concise string for debugging/printing (e.g., in logs)."""
        pass

    @abstractmethod
    def pull(self) -> int:
        """Choose an arm index to pull for the current step."""
        pass

    @abstractmethod
    def update(self, arm: int, reward: float) -> None:
        """Update the estimator(s) after observing a reward.

        Args:
            arm: Which arm was pulled.
            reward: Observed reward.
        """
        pass

    @abstractmethod
    def experiment(self) -> pd.DataFrame:
        """Run the full experiment and collect per-trial rows.

        Returns:
            DataFrame with columns {Bandit, Reward, Algorithm}.
        """
        pass

    @abstractmethod
    def report(self) -> None:
        """Log final cumulative reward and regret via the configured logger."""
        pass

#--------------------------------------#


class Visualization():
    """Lightweight plotting helpers.

    These utilities are notebook-aware and will attempt to display inline when
    running in Jupyter with a non-GUI backend.
    """

    @staticmethod
    def _render_figure(fig) -> None:
        """Render a figure in diverse environments (Jupyter or desktop).

        - If running in a notebook, use IPython.display.
        - Otherwise call plt.show() which relies on the TkAgg backend set globally.
        """
        backend = mpl.get_backend().lower()
        if _ipy_display is not None and ('inline' in backend or 'nbagg' in backend):
            _ipy_display(fig)
            plt.close(fig)
        else:
            try:
                plt.show()
                plt.close(fig)
            except Exception:
                import tempfile, os
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
                fig.savefig(tmp.name, dpi=150)
                logger.info(f"Saved figure to {os.path.abspath(tmp.name)} (non-GUI backend)")

    def plot1(self, history: Dict[str, Any], title_suffix: str, save_path: Optional[str] = None) -> None:
        """Visualize the learning curve for a single algorithm.

        Produces line plots of cumulative average reward in linear and log scale.

        Args:
            history: Dict with keys 'reward_per_trial' at minimum.
            title_suffix: Short name to include in the plot title.
            save_path: File path to save PNG; if None, uses a default name.
        """
        try:
            rewards = np.array(history.get('reward_per_trial', []))
            if rewards.size == 0:
                logger.warning("Empty reward history; skipping plot1")
                return
            cum_avg = np.cumsum(rewards) / (np.arange(len(rewards)) + 1)
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            axes[0].plot(cum_avg)
            axes[0].set_title(f"Cumulative average reward ({title_suffix})")
            axes[0].set_xlabel("Trial")
            axes[0].set_ylabel("Average reward")
            axes[1].plot(cum_avg)
            axes[1].set_title("Log scale")
            axes[1].set_xlabel("Trial")
            axes[1].set_ylabel("Average reward")
            axes[1].set_yscale('log')
            plt.tight_layout()
            self._render_figure(fig)

        except Exception as e:
            logger.error(f"Failed to create plot1 for {title_suffix}: {e}")

    def plot2(self, eg_history: Dict[str, Any], ts_history: Dict[str, Any], save_path: str = "plot_comparison.png") -> None:
        """Compare cumulative rewards and regrets between two algorithms.

        Args:
            eg_history: Epsilon-Greedy history dict.
            ts_history: Thompson Sampling history dict.
            save_path: PNG path to save the comparison plot.
        """
        try:
            def cum(arr):
                a = np.array(arr)
                return np.cumsum(a)
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            axes[0].plot(cum(eg_history['reward_per_trial']), label='Epsilon-Greedy')
            axes[0].plot(cum(ts_history['reward_per_trial']), label='Thompson Sampling')
            axes[0].set_title('Cumulative Rewards')
            axes[0].set_xlabel('Trial')
            axes[0].set_ylabel('Cumulative Reward')
            axes[0].legend()
            axes[1].plot(cum(eg_history['regret_per_trial']), label='Epsilon-Greedy')
            axes[1].plot(cum(ts_history['regret_per_trial']), label='Thompson Sampling')
            axes[1].set_title('Cumulative Regret')
            axes[1].set_xlabel('Trial')
            axes[1].set_ylabel('Cumulative Regret')
            axes[1].legend()
            plt.tight_layout()
            self._render_figure(fig)

        except Exception as e:
            logger.error(f"Failed to create comparison plot: {e}")

#--------------------------------------#

class EpsilonGreedy(Bandit):
    """Epsilon-Greedy with practical guardrails.

    Compared to the textbook ϵ-greedy, this version avoids early lock-in and
    premature exploitation by:
    - Using a slower decay (1/√t) so exploration fades more gracefully
    - Enforcing an exploration floor (ϵ_min)
    - Supporting an optional warm-start (sample each arm k times up-front)
    - Supporting optimistic initialization (encourages early coverage)

    Rewards are modeled as Gaussian(arm_mean, 1.0).
    """

    def __init__(
        self,
        p: List[float],
        n_trials: int = 20000,
        epsilon: float = 1.0,
        decay: str = '1/sqrt(t)',
        epsilon_min: float = 0.02,
        decay_c: float = 1.0,
        warm_start_pulls: int = 10,
        optimistic_init: Optional[float] = None,
        seed: Optional[int] = 42,
    ):
        self.true_rewards = np.array(p, dtype=float)
        self.n_arms = len(self.true_rewards)
        self.n_trials = n_trials
        self.base_epsilon = epsilon
        self.decay = decay
        self.epsilon_min = epsilon_min
        self.decay_c = decay_c
        self.warm_start_pulls = max(0, int(warm_start_pulls))
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros(self.n_arms, dtype=int)
        if optimistic_init is None:
            self.estimates = np.zeros(self.n_arms, dtype=float)
        else:
            self.estimates = np.ones(self.n_arms, dtype=float) * float(optimistic_init)
        self.history = {
            'chosen_arm': [],
            'reward_per_trial': [],
            'regret_per_trial': [],
        }

    def __repr__(self):
        return f"EpsilonGreedy(n_arms={self.n_arms}, n_trials={self.n_trials}, decay={self.decay})"

    def _current_epsilon(self, t: int) -> float:
        if self.decay == '1/t':
            eps = self.base_epsilon / max(1, t)
        elif self.decay in ('1/sqrt(t)', '1/sqrt'):
            eps = self.decay_c * self.base_epsilon / np.sqrt(max(1, t))
        else:
            eps = self.base_epsilon
        return float(max(self.epsilon_min, min(1.0, eps)))

    def pull(self) -> int:
        t = len(self.history['reward_per_trial']) + 1
        eps = self._current_epsilon(t)
        if self.rng.random() < eps:
            return int(self.rng.integers(0, self.n_arms))
        return int(np.argmax(self.estimates))

    def update(self, arm: int, reward: float):
        self.counts[arm] += 1
        n = self.counts[arm]
        value = self.estimates[arm]
        self.estimates[arm] = value + (reward - value) / n

    def _sample_reward(self, arm: int) -> float:
        return float(self.rng.normal(loc=self.true_rewards[arm], scale=1.0))

    def experiment(self) -> pd.DataFrame:
        best_mean = float(np.max(self.true_rewards))
        rows = []
        for arm in range(self.n_arms):
            for _ in range(self.warm_start_pulls):
                reward = self._sample_reward(arm)
                regret = best_mean - self.true_rewards[arm]
                self.update(arm, reward)
                self.history['chosen_arm'].append(arm)
                self.history['reward_per_trial'].append(reward)
                self.history['regret_per_trial'].append(regret)
                rows.append({'Bandit': arm, 'Reward': reward, 'Algorithm': 'EpsilonGreedy'})
        for t in range(1, self.n_trials + 1):
            arm = self.pull()
            reward = self._sample_reward(arm)
            regret = best_mean - self.true_rewards[arm]
            self.update(arm, reward)
            self.history['chosen_arm'].append(arm)
            self.history['reward_per_trial'].append(reward)
            self.history['regret_per_trial'].append(regret)
            rows.append({'Bandit': arm, 'Reward': reward, 'Algorithm': 'EpsilonGreedy'})
        return pd.DataFrame(rows)

    def report(self):
        rewards = np.array(self.history['reward_per_trial'])
        regrets = np.array(self.history['regret_per_trial'])
        logger.info(f"EpsilonGreedy cumulative reward: {rewards.sum():.2f}")
        logger.info(f"EpsilonGreedy cumulative regret: {regrets.sum():.2f}")

#--------------------------------------#

class ThompsonSampling(Bandit):
    """Thompson Sampling under a normal–normal model.

    For each arm we maintain a Gaussian posterior over the mean reward. The
    observational variance is τ² = 1/precision.
    """

    def __init__(self, p: List[float], n_trials: int = 20000, precision: float = 1.0, seed: Optional[int] = 123):
        self.true_rewards = np.array(p, dtype=float)
        self.n_arms = len(self.true_rewards)
        self.n_trials = n_trials
        self.tau2 = float(1.0 / precision)
        self.rng = np.random.default_rng(seed)
        self.prior_mean = np.zeros(self.n_arms, dtype=float)
        self.prior_var = np.ones(self.n_arms, dtype=float) * 1e6
        self.posterior_mean = self.prior_mean.copy()
        self.posterior_var = self.prior_var.copy()
        self.history = {
            'chosen_arm': [],
            'reward_per_trial': [],
            'regret_per_trial': [],
        }

    def __repr__(self):
        return f"ThompsonSampling(n_arms={self.n_arms}, n_trials={self.n_trials}, precision={1.0/self.tau2:.2f})"

    def pull(self) -> int:
        samples = self.rng.normal(loc=self.posterior_mean, scale=np.sqrt(self.posterior_var))
        return int(np.argmax(samples))

    def update(self, arm: int, reward: float):
        mu0 = self.posterior_mean[arm]
        v0 = self.posterior_var[arm]
        vt = 1.0 / (1.0 / v0 + 1.0 / self.tau2)
        mt = vt * (mu0 / v0 + reward / self.tau2)
        self.posterior_var[arm] = vt
        self.posterior_mean[arm] = mt

    def _sample_reward(self, arm: int) -> float:
        return float(self.rng.normal(loc=self.true_rewards[arm], scale=np.sqrt(self.tau2)))

    def experiment(self) -> pd.DataFrame:
        best_mean = float(np.max(self.true_rewards))
        rows = []
        for t in range(1, self.n_trials + 1):
            arm = self.pull()
            reward = self._sample_reward(arm)
            regret = best_mean - self.true_rewards[arm]
            self.update(arm, reward)
            self.history['chosen_arm'].append(arm)
            self.history['reward_per_trial'].append(reward)
            self.history['regret_per_trial'].append(regret)
            rows.append({'Bandit': arm, 'Reward': reward, 'Algorithm': 'ThompsonSampling'})
        return pd.DataFrame(rows)

    def report(self):
        rewards = np.array(self.history['reward_per_trial'])
        regrets = np.array(self.history['regret_per_trial'])
        logger.info(f"ThompsonSampling cumulative reward: {rewards.sum():.2f}")
        logger.info(f"ThompsonSampling cumulative regret: {regrets.sum():.2f}")


def comparison():
    """Run both algorithms on the same bandit and produce outputs.

    What it does
    - Runs Epsilon-Greedy and Thompson Sampling on the same instance
    - Logs cumulative reward and regret
    - Writes a long-format rewards CSV for downstream analysis
    - Displays learning curves for each algorithm and a comparison figure
    """
    true_means = [1, 2, 3, 4]
    n_trials = 20000
    eg = EpsilonGreedy(true_means, n_trials=n_trials, epsilon=1.0, decay='1/t', warm_start_pulls=0)
    ts = ThompsonSampling(true_means, n_trials=n_trials, precision=1.0)
    df_eg = eg.experiment()
    df_ts = ts.experiment()
    eg.report()
    ts.report()
    df = pd.concat([df_eg, df_ts], ignore_index=True)
    csv_path = 'rewards.csv'
    df.to_csv(csv_path, index=False)
    logger.info(f"Saved rewards to {csv_path}")
    viz = Visualization()
    viz.plot1(eg.history, title_suffix='Epsilon Greedy', save_path='plot_learning_epsilon_greedy.png')
    viz.plot1(ts.history, title_suffix='Thompson Sampling', save_path='plot_learning_thompson_sampling.png')
    viz.plot2(eg.history, ts.history, save_path='plot_comparison.png')

