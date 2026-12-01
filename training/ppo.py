import math
from statistics import mean, pstdev
from time import perf_counter

import torch
from tqdm import tqdm

from training.grpo import _step_branch_scores, clipped_token_loss, prepare_update
from training.gspo import _step

FEATURE_CLIP = 10.0
FEATURE_EPSILON = 1e-6
PPO_DEFAULTS = {"gamma": 1.0, "gae_lambda": 0.95, "value_learning_rate": 1e-3, "value_steps": 10,
                "value_width": 256}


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


def _token_epoch(policy, routes, n_routes, clip_range, check_atol, description):
    """Accumulate one epoch's clipped token loss in .grad, with each step's own advantage.

    Each decision token of step k gets the PPO term -min(r A_k, clip(r) A_k); terms are
    averaged over a route's decision tokens, then over all routes, as in GRPO. With
    check_atol (first epoch), every recorded probability must be reproduced.
    """
    stats = {"loss": 0.0, "branch_tokens": 0, "clipped_tokens": 0, "max_abs_log_prob_error": 0.0}
    ratios = []
    with tqdm(total=sum(count for _, _, count in routes), desc=description, unit="token") as progress:
        for episode, step_advantages, count in routes:
            for step, advantage in zip(episode["steps"], step_advantages):
                branches = _step_branch_scores(policy, step)
                if not branches:
                    continue
                loss = 0
                for current, old in branches:
                    difference = current.detach().item() - old
                    if not math.isfinite(difference):
                        raise RuntimeError("A probability ratio became nonfinite; optimizer was not stepped.")
                    if check_atol is not None and abs(difference) > check_atol:
                        raise RuntimeError("Behavior log probabilities do not match: collect fresh rollouts "
                                           "with unchanged weights and masks.")
                    ratio = math.exp(difference)
                    ratios.append(ratio)
                    stats["clipped_tokens"] += ((advantage > 0 and ratio > 1 + clip_range)
                                                or (advantage < 0 and ratio < 1 - clip_range))
                    stats["max_abs_log_prob_error"] = max(stats["max_abs_log_prob_error"], abs(difference))
                    loss = loss + clipped_token_loss(current, current.new_tensor(old), advantage, clip_range)
                loss = loss / (count * n_routes)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite PPO loss; optimizer was not stepped.")
                loss.backward()
                stats["loss"] += loss.detach().item()
                progress.update(len(branches))
    stats.update(branch_tokens=len(ratios), clipped_fraction=stats["clipped_tokens"] / len(ratios),
                 ratio_mean=mean(ratios), ratio_min=min(ratios), ratio_max=max(ratios))
    return stats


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
    frozen = [(p, p._version) for p in policy.model.parameters() if not p.requires_grad]
    initial = [p.detach().clone() for p in trainable]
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
        decision =[raw[i][k] for i, (episode, _, _) in enumerate(rows) for k in _decision_steps(episode)]
        center, spread = mean(decision), pstdev(decision)
        if not spread:
            raise ValueError("All decision-step advantages are equal; nothing to learn from.")
        routes = [(episode, [(a - center) / spread for a in raw[i]], count)
                  for i, (episode, _, count) in enumerate(rows) if count]
        result.update(active_routes=len(routes), active_branch_tokens=sum(count for _, _, count in routes),
                      advantage={"raw_mean": center, "raw_std": spread, "decision_steps": len(decision)})

        for epoch in range(1, update_epochs + 1):
            epoch_started = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            policy.model.train()
            stats = _token_epoch(policy, routes, len(rows), clip_range,
                                 check_atol=atol if epoch == 1 else None,
                                 description=f"PPO epoch {epoch} gradients")
            stats["epoch"] = epoch
            stepped = _step(optimizer, trainable, frozen, max_grad_norm, stats)
            stats["optimizer_step_applied"] = stepped
            stats["seconds"] = perf_counter() - epoch_started
            optimizer.zero_grad(set_to_none=True)
            if epoch == 1:
                result["initial_probability_checks_passed"] = True
                result["max_initial_token_log_prob_error"] = stats["max_abs_log_prob_error"]
                result["max_initial_ratio_error"] = max(abs(stats["ratio_max"] - 1), abs(stats["ratio_min"] - 1))
                result["loss"] = stats["loss"]
                result["gradient_norm_before_clipping"] = stats["gradient_norm_before_clipping"]
                result["optimizer_step_applied"] = stepped
                if not stepped:
                    result["skip_reason"] = "Accumulated adapter gradient is zero."
                    break
                result["optimizer_steps"] = 1
            else:
                if not stepped:
                    stats["skip_reason"] = "Every token was clipped, so the gradient is zero."
                result["later_epochs"].append(stats)
                if not stepped:
                    break
                result["optimizer_steps"] += 1
        result["adapters_changed"] = any(not torch.equal(p.detach(), before) for p, before in zip(trainable, initial))
        result["base_parameter_versions_unchanged"] = all(p._version == before for p, before in frozen)

        critic_started = perf_counter()
        all_features = torch.cat(features)
        loss_before, loss_after = critic.fit(all_features, targets)
        result["critic"] = {
            "states": len(targets), "explained_variance": explained_variance(old_values, targets),
            "value_mean": mean(old_values), "value_std": pstdev(old_values), "target_mean": mean(targets),
            "loss_before": loss_before, "loss_after": loss_after, "steps": critic.steps,
        }
        result["timings"]["critic_seconds"] = perf_counter() - critic_started
        result["timings"]["gradient_seconds"] = perf_counter() - started
        if not check_post_update or not result["optimizer_step_applied"]:
            return result
        policy.model.eval()
        checking_started = perf_counter()
        ratios = []
        with torch.no_grad():
            for episode, _, _ in routes:
                for step in episode["steps"]:
                    for current, old in _step_branch_scores(policy, step):
                        ratio = math.exp(current.item() - old)
                        if not math.isfinite(ratio):
                            raise RuntimeError("A post-update probability ratio is nonfinite.")
                        ratios.append(ratio)
        result["post_update_token_ratio"] = {
            "mean": mean(ratios), "min": min(ratios), "max": max(ratios),
            "fraction_outside_clip_range": mean(not 1 - clip_range <= r <= 1 + clip_range for r in ratios),
        }
        result["timings"]["post_check_seconds"] = perf_counter() - checking_started
        return result
    finally:
        optimizer.zero_grad(set_to_none=True)
        policy.model.eval()
