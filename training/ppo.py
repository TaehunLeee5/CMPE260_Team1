import math
from functools import partial
from statistics import mean, pstdev
from time import perf_counter

import torch
from tqdm import tqdm

from training import trainer
from training.trainer import check_token_ratios, prepare_update, run_epochs, token_epoch

FEATURE_CLIP = 10.0
FEATURE_EPSILON = 1e-6
PPO_DEFAULTS = {"gamma": 1.0, "gae_lambda": 0.95, "value_learning_rate": 1e-3, "value_steps": 10,
                "value_width": 256}
SETTINGS = {
    "algorithm": "constrained_token_ppo_gae",
    "advantage_divisor": "population_std_over_decision_steps_in_batch",
    "loss_normalization": "mean_branch_tokens_per_route_then_mean_all_routes",
    "critic": ("float32 MLP hidden_size-256-tanh-1 on the detached last-prompt-token hidden state, features "
               "standardized by running mean/variance and clipped to +-10, own AdamW, zero-initialized output"),
    "value_pass": "one_no_grad_forward_per_step_before_policy_epochs",
}


class Critic:
    """State-value head V(s) on the policy's hidden state at the last prompt token.

    The input is the final normalized hidden state the policy computes right before it
    acts, detached, so value training never changes the policy's LoRA weights: the
    policy update has the same form as GRPO's and only the advantages differ. The head
    is a small float32 MLP with its own AdamW optimizer. Its last layer starts at zero
    (V = 0), and it is initialized from its own seeded random stream, so creating it
    leaves the training random stream untouched.

    LLM hidden states have a few huge, nearly constant dimensions. Unscaled, they
    saturate the tanh layer and every state gets the same value. So each feature is
    standardized with the running mean and variance of all states seen so far (updated
    once per batch, saved with the critic) and clipped to +-FEATURE_CLIP.
    """

    def __init__(self, hidden_size, device, learning_rate, steps, width=256, seed=0):
        """Build the head and its optimizer; steps is the number of full-batch fits per batch."""
        if steps < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("The critic needs at least one step and a positive learning rate.")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.head = torch.nn.Sequential(torch.nn.Linear(hidden_size, width), torch.nn.Tanh(),
                                            torch.nn.Linear(width, 1))
        torch.nn.init.zeros_(self.head[2].weight)
        torch.nn.init.zeros_(self.head[2].bias)
        self.head.to(device=device, dtype=torch.float32)
        self.optimizer = torch.optim.AdamW(self.head.parameters(), lr=learning_rate, weight_decay=0.0)
        self.steps = steps
        self.count = 0
        self.mean = torch.zeros(hidden_size, dtype=torch.float64, device=device)
        self.m2 = torch.zeros(hidden_size, dtype=torch.float64, device=device)

    def observe(self, features):
        """Merge a batch of states into the running feature mean and variance (Chan et al.)."""
        batch = features.to(torch.float64)
        count, mean = batch.shape[0], batch.mean(dim=0)
        m2 = ((batch - mean) ** 2).sum(dim=0)
        total = self.count + count
        delta = mean - self.mean
        self.mean = self.mean + delta * count / total
        self.m2 = self.m2 + m2 + delta ** 2 * self.count * count / total
        self.count = total

    def normalize(self, features):
        """Standardize features with the running statistics, clipped to +-FEATURE_CLIP."""
        if not self.count:
            raise RuntimeError("The critic has not observed any states yet.")
        scale = (self.m2 / self.count + FEATURE_EPSILON).sqrt()
        return ((features.to(torch.float64) - self.mean) / scale).clamp(-FEATURE_CLIP, FEATURE_CLIP).float()

    def values(self, features):
        """V(s) for a (states, hidden_size) float32 tensor, without gradients."""
        with torch.no_grad():
            return self.head(self.normalize(features)).squeeze(-1)

    def fit(self, features, returns):
        """Take self.steps full-batch MSE steps toward the returns; return the loss before and after."""
        target = torch.as_tensor(returns, dtype=torch.float32, device=features.device)
        before = torch.nn.functional.mse_loss(self.values(features), target).item()
        inputs = self.normalize(features)
        for _ in range(self.steps):
            loss = torch.nn.functional.mse_loss(self.head(inputs).squeeze(-1), target)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite critic loss.")
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        after = torch.nn.functional.mse_loss(self.values(features), target).item()
        return before, after

    def state_dict(self):
        """Head weights, optimizer state and feature statistics, for training checkpoints."""
        return {"head": self.head.state_dict(), "optimizer": self.optimizer.state_dict(), "steps": self.steps,
                "count": self.count, "mean": self.mean, "m2": self.m2}

    def load_state_dict(self, state):
        """Restore what state_dict saved."""
        self.head.load_state_dict(state["head"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.steps = state["steps"]
        self.count = state["count"]
        self.mean = state["mean"].to(self.mean.device, torch.float64)
        self.m2 = state["m2"].to(self.m2.device, torch.float64)


def state_features(policy, episode):
    """Hidden state at the last prompt token of every step, as a (steps, hidden_size) float32 tensor."""
    with torch.no_grad():
        return torch.stack([policy._hidden(step["prompt_ids"])[0][-1].float() for step in episode["steps"]])


def generalized_advantages(rewards, values, gamma, gae_lambda):
    """GAE over one episode; returns (advantages, value targets).

    The last step always ends the episode (target reached or action budget used, and
    the remaining budget is part of the state), so the value after it is 0.
    """
    advantages, running, following = [0.0] * len(rewards), 0.0, 0.0
    for k in reversed(range(len(rewards))):
        delta = rewards[k] + gamma * following - values[k]
        running = delta + gamma * gae_lambda * running
        advantages[k], following = running, values[k]
    return advantages, [a + v for a, v in zip(advantages, values)]


def explained_variance(values, returns):
    """1 - Var(returns - values) / Var(returns): how much of the targets the critic predicted."""
    spread = pstdev(returns) ** 2
    if not spread:
        return None
    return 1 - pstdev([r - v for r, v in zip(returns, values)]) ** 2 / spread


def _decision_steps(episode):
    """Indices of steps with at least one token that had more than one legal choice."""
    return [k for k, step in enumerate(episode["steps"]) if any(len(c) > 1 for c in step["token_choices"])]


def ppo_update(policy, groups, optimizer, clip_range=0.2, max_grad_norm=1.0, atol=1e-4, *,
               check_post_update=True, min_advantage_std=None, update_epochs=1, critic,
               gamma=1.0, gae_lambda=0.95):
    """PPO with GAE advantages from a learned critic, on the same batches GRPO uses.

    1. Value pass: one no-gradient forward per step gives each state's features; they
       update the critic's feature statistics, then give V_old(s).
    2. GAE (gamma, lambda) with the environment's per-step rewards gives each step's
       advantage and value target; advantages are normalized over all decision steps
       in the batch (population std).
    3. Policy: update_epochs clipped token-ratio epochs, exactly as in GRPO but with
       per-step instead of per-route advantages. The first epoch is on-policy and must
       reproduce every recorded probability within atol.
    4. Critic: critic.steps full-batch MSE steps on the features and value targets.

    Group structure is only used for the shared report fields; every route trains.
    """
    started = perf_counter()
    trainable, rows, _, result = prepare_update(
        policy, groups, optimizer, clip_range, max_grad_norm, update_epochs, min_advantage_std)
    if not 0 < gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError("Use 0 < gamma <= 1 and 0 <= gae_lambda <= 1.")
    result.update(advantage_estimator="gae", critic=None, active_routes=0, active_branch_tokens=0)
    try:
        policy.model.eval()
        valued_at = perf_counter()
        features = [state_features(policy, episode) for episode, _, _ in tqdm(rows, desc="Value pass", unit="route")]
        critic.observe(torch.cat(features))
        old_values, targets, raw = [], [], []
        for (episode, _, _), route_features in zip(rows, features):
            values = critic.values(route_features).tolist()
            rewards = [step["reward"] for step in episode["steps"]]
            if not math.isclose(sum(rewards), episode["episode_return"], abs_tol=1e-9):
                raise ValueError("Step rewards do not add up to the episode return.")
            advantages, returns = generalized_advantages(rewards, values, gamma, gae_lambda)
            old_values.extend(values)
            targets.extend(returns)
            raw.append(advantages)
        result["timings"]["value_pass_seconds"] = perf_counter() - valued_at
        decision = [raw[i][k] for i, (episode, _, _) in enumerate(rows) for k in _decision_steps(episode)]
        center, spread = mean(decision), pstdev(decision)
        if not spread:
            raise ValueError("All decision-step advantages are equal; nothing to learn from.")
        routes = [(episode, [(a - center) / spread for a in raw[i]], count)
                  for i, (episode, _, count) in enumerate(rows) if count]
        result.update(active_routes=len(routes), active_branch_tokens=sum(count for _, _, count in routes),
                      advantage={"raw_mean": center, "raw_std": spread, "decision_steps": len(decision)})
        run_epochs(policy, optimizer, trainable, result,
                   lambda epoch, check_atol: token_epoch(policy, routes, len(rows), clip_range, check_atol,
                                                         f"PPO epoch {epoch} gradients"),
                   update_epochs, max_grad_norm, atol, "token")

        critic_started = perf_counter()
        loss_before, loss_after = critic.fit(torch.cat(features), targets)
        result["critic"] = {
            "states": len(targets), "explained_variance": explained_variance(old_values, targets),
            "value_mean": mean(old_values), "value_std": pstdev(old_values), "target_mean": mean(targets),
            "loss_before": loss_before, "loss_after": loss_after, "steps": critic.steps,
        }
        result["timings"]["critic_seconds"] = perf_counter() - critic_started
        result["timings"]["gradient_seconds"] = perf_counter() - started
        if check_post_update and result["optimizer_step_applied"]:
            check_token_ratios(policy, routes, clip_range, result)
        return result
    finally:
        optimizer.zero_grad(set_to_none=True)
        policy.model.eval()


def add_arguments(parser):
    """PPO's own flags: GAE lambda and the critic's learning rate and steps per batch."""
    parser.add_argument("--gae-lambda", type=float, help=f"Default: {PPO_DEFAULTS['gae_lambda']}")
    parser.add_argument("--value-learning-rate", type=float,
                        help=f"Critic learning rate. Default: {PPO_DEFAULTS['value_learning_rate']}")
    parser.add_argument("--value-steps", type=int,
                        help=f"Critic steps per batch. Default: {PPO_DEFAULTS['value_steps']}")


def check_settings(config, supplied):
    """Reject a new run whose GAE lambda, critic steps or critic learning rate is out of range."""
    if not 0 <= config["gae_lambda"] <= 1 or config["value_steps"] < 1 or \
            not math.isfinite(config["value_learning_rate"]) or config["value_learning_rate"] <= 0:
        raise ValueError("Use 0 <= --gae-lambda <= 1, --value-steps >= 1 and a positive --value-learning-rate.")


def prepare(config, policy):
    """Build the critic and bind it, with gamma and lambda, to ppo_update; returns (update, critic)."""
    critic = Critic(policy.model.config.hidden_size, policy.model.device, config["value_learning_rate"],
                    config["value_steps"], width=config["value_width"], seed=config["seed"])
    return partial(ppo_update, critic=critic, gamma=config["gamma"], gae_lambda=config["gae_lambda"]), critic


def main():
    """Train PPO from the command line; see README.md for the commands."""
    trainer.main("ppo", ppo_update, SETTINGS, defaults=PPO_DEFAULTS, add_arguments=add_arguments,
                 check=check_settings, prepare=prepare)


if __name__ == "__main__":
    main()
