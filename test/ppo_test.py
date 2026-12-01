import json
from copy import deepcopy

import pytest
import torch

from gspo_test import TRAIN_ARGS, first_step_gradients, gspo_group, read_report, run_cli, tiny_training_setup
from llm_policy_test import adapter_weights, lora_actor, observation, policy
from policy.llm_policy import WikiGamePolicy
from training.grpo import grpo_update
from training.ppo import Critic, explained_variance, generalized_advantages, ppo_update, state_features
from training.trainer import _branch_count, group_advantages, token_epoch

GAMMA, LAMBDA = 1.0, 0.95


def rewarded_group(actor, observation, monkeypatch):
    """The two-route GSPO test group with per-step rewards that add up to each return."""
    group = gspo_group(actor, observation, monkeypatch)
    for episode in group:
        for step in episode["steps"]:
            step["reward"] = 0.0
        episode["steps"][-1]["reward"] = episode["episode_return"]
    group[0]["steps"][0]["reward"], group[0]["steps"][-1]["reward"] = 0.25, 0.75
    return group


def make_critic(actor, steps=3, learning_rate=1e-2):
    """A critic sized for the tiny test model."""
    return Critic(actor.model.config.hidden_size, actor.model.device, learning_rate, steps, width=8, seed=0)


def adamw(actor, learning_rate):
    """AdamW over the adapter parameters, as in training."""
    return torch.optim.AdamW((p for p in actor.model.parameters() if p.requires_grad),
                             lr=learning_rate, weight_decay=0)


def manual_advantages(actor, critic, groups):
    """Per-step advantages and value targets computed directly from the definitions."""
    advantages, targets, decision = [], [], []
    for group in groups:
        for episode in group:
            values = critic.values(state_features(actor, episode)).tolist()
            rewards = [step["reward"] for step in episode["steps"]]
            route, following, running = [0.0] * len(rewards), 0.0, 0.0
            for k in reversed(range(len(rewards))):
                running = rewards[k] + GAMMA * following - values[k] + GAMMA * LAMBDA * running
                route[k], following = running, values[k]
            advantages.append(route)
            targets += [a + v for a, v in zip(route, values)]
            decision += [a for a, step in zip(route, episode["steps"])
                         if any(len(c) > 1 for c in step["token_choices"])]
    center = sum(decision) / len(decision)
    spread = (sum((a - center) ** 2 for a in decision) / len(decision)) ** 0.5
    return [[(a - center) / spread for a in route] for route in advantages], targets


def manual_token_loss(actor, episodes, advantages, clip_range):
    """The full-graph PPO policy loss written out directly from the formula."""
    loss = 0
    for episode, route in zip(episodes, advantages):
        count = _branch_count(episode)
        for step, advantage in zip(episode["steps"], route):
            mask = torch.tensor([len(c) > 1 for c in step["token_choices"]])
            current = actor.get_token_log_probs(step["prompt_ids"], step["token_ids"], step["token_choices"])[mask]
            ratio = (current - torch.tensor(step["token_log_probs"])[mask]).exp()
            terms = torch.minimum(ratio * advantage, ratio.clamp(1 - clip_range, 1 + clip_range) * advantage)
            loss = loss - terms.sum() / (count * len(episodes))
    return loss


def test_generalized_advantages_by_hand():
    """GAE with gamma 1: lambda 1 gives returns-to-go minus values; the last value is followed by 0."""
    rewards, values = [0.0, 0.1, 1.2], [0.5, 0.4, 0.3]
    advantages, targets = generalized_advantages(rewards, values, 1.0, 1.0)
    assert advantages == pytest.approx([1.3 - 0.5, 1.3 - 0.4, 1.2 - 0.3])
    assert targets == pytest.approx([1.3, 1.3, 1.2])
    advantages, _ = generalized_advantages(rewards, values, 1.0, 0.5)
    deltas = [0.0 + 0.4 - 0.5, 0.1 + 0.3 - 0.4, 1.2 - 0.3]
    assert advantages == pytest.approx([deltas[0] + 0.5 * deltas[1] + 0.25 * deltas[2],
                                        deltas[1] + 0.5 * deltas[2], deltas[2]])


def test_explained_variance():
    """Perfect predictions explain everything, a constant explains nothing, constant targets give None."""
    assert explained_variance([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert explained_variance([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0)
    assert explained_variance([0.0, 1.0], [1.0, 1.0]) is None


def test_critic_starts_at_zero_fits_and_round_trips():
    """V = 0 at first, fitting lowers the loss, the training random stream is untouched, and state restores."""
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)
    critic = Critic(16, "cpu", 1e-2, 20, width=8, seed=1)
    assert torch.equal(torch.rand(3), expected)
    features = torch.randn(30, 16, generator=torch.Generator().manual_seed(0))
    targets = features[:, 0].tolist()
    critic.observe(features)
    assert torch.equal(critic.values(features), torch.zeros(30))
    before, after = critic.fit(features, targets)
    assert after < before
    copy = Critic(16, "cpu", 1e-2, 20, width=8, seed=2)
    copy.load_state_dict(deepcopy(critic.state_dict()))
    assert torch.equal(copy.values(features), critic.values(features))
    assert copy.count == 30 and torch.equal(copy.mean, critic.mean) and torch.equal(copy.m2, critic.m2)
    assert copy.optimizer.state_dict()["state"].keys() == critic.optimizer.state_dict()["state"].keys()


def test_running_feature_statistics_match_all_states_seen():
    """Batch-by-batch statistics equal the mean and variance of every state seen so far."""
    critic = Critic(4, "cpu", 1e-2, 1, width=8)
    batches = [torch.randn(n, 4, generator=torch.Generator().manual_seed(n)) * 3 + 7 for n in (5, 1, 12)]
    for batch in batches:
        critic.observe(batch)
    seen = torch.cat(batches).double()
    assert critic.count == 18
    assert torch.allclose(critic.mean, seen.mean(dim=0))
    assert torch.allclose(critic.m2 / critic.count, seen.var(dim=0, unbiased=False))
    assert torch.allclose(critic.normalize(seen.float()).double().mean(dim=0), torch.zeros(4, dtype=torch.float64),
                          atol=1e-6)


def test_critic_learns_despite_huge_constant_features():
    """LLM-like features with huge, nearly constant dimensions still give state-dependent values."""
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(200, 64, generator=generator) * 0.05
    features[:, 0] = 500 + torch.randn(200, generator=generator) * 0.01
    features[:, 1] = -300
    targets = (features[:, 2] * 10).tolist()
    critic = Critic(64, "cpu", 1e-3, 10, width=256, seed=0)
    critic.observe(features)
    for _ in range(10):
        critic.fit(features, targets)
    assert explained_variance(critic.values(features).tolist(), targets) > 0.8


def test_policy_gradient_equals_grpo_with_route_advantages(policy, observation, monkeypatch):
    """Given GRPO's advantage at every step of a route, the PPO policy loss has GRPO's gradient."""
    actor = lora_actor(policy)
    group = rewarded_group(actor, observation, monkeypatch)
    grpo_actor = WikiGamePolicy(model=deepcopy(actor.model), tokenizer=policy.tokenizer)
    expected, _ = first_step_gradients(
        grpo_actor, [deepcopy(group)],
        lambda a, g, o: grpo_update(a, g, o, max_grad_norm=1e9, atol=1e-5, check_post_update=False), monkeypatch)
    advantages = group_advantages([e["episode_return"] for e in group])
    routes = [(e, [a] * len(e["steps"]), _branch_count(e)) for e, a in zip(group, advantages)]
    actor.model.train()
    stats = token_epoch(actor, routes, len(group), 0.2, 1e-5, "test")
    actor.model.eval()
    actual = {n: p.grad for n, p in actor.model.named_parameters() if p.grad is not None}
    assert expected and expected.keys() == actual.keys()
    for name in expected:
        assert torch.allclose(actual[name], expected[name], atol=1e-6, rtol=1e-5), name
    assert stats["clipped_tokens"] == 0 and stats["ratio_max"] == pytest.approx(1, abs=1e-5)


@pytest.mark.parametrize("clip_range", [0.5, 0.01])
def test_two_epochs_equal_manual_ppo_steps(policy, observation, monkeypatch, clip_range):
    """Advantages, both policy epochs and the critic fit match a direct implementation."""
    first = lora_actor(policy)
    group = rewarded_group(first, observation, monkeypatch)
    second = WikiGamePolicy(model=deepcopy(first.model), tokenizer=policy.tokenizer)
    critic, reference_critic = make_critic(first), make_critic(second)
    warm = torch.randn(6, first.model.config.hidden_size, generator=torch.Generator().manual_seed(3))
    for each in (critic, reference_critic):
        each.observe(warm)
        each.fit(warm, [0.3] * 6)
    result = ppo_update(first, [group], adamw(first, 0.05), clip_range, max_grad_norm=1e9, atol=1e-5,
                        check_post_update=True, update_epochs=2, critic=critic,
                        gamma=GAMMA, gae_lambda=LAMBDA)

    second.model.eval()
    features = torch.cat([state_features(second, e) for e in group])
    reference_critic.observe(features)
    advantages, targets = manual_advantages(second, reference_critic, [group])
    optimizer = adamw(second, 0.05)
    for epoch in range(2):
        second.model.train()
        loss = manual_token_loss(second, group, advantages, clip_range)
        loss.backward()
        stepped = any(p.grad is not None and p.grad.abs().sum() > 0
                      for p in second.model.parameters() if p.requires_grad)
        if stepped:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = result["loss"] if epoch == 0 else result["later_epochs"][0]["loss"]
        assert epoch_loss == pytest.approx(loss.item(), abs=1e-6)
    second.model.eval()
    expected, actual = adapter_weights(second), adapter_weights(first)
    for name in expected:
        assert torch.allclose(actual[name], expected[name], atol=1e-6, rtol=1e-5), name
    reference_critic.fit(features, targets)
    assert torch.allclose(critic.values(features), reference_critic.values(features), atol=1e-6)
    assert result["critic"]["states"] == len(targets) and critic.count == 6 + len(targets)
    assert result["critic"]["loss_after"] < result["critic"]["loss_before"]
    assert result["advantage"]["decision_steps"] == 3
    if clip_range == 0.01:
        assert result["later_epochs"][0]["clipped_tokens"] >= 1
    assert result["post_update_token_ratio"] is not None
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert not first.model.training


def test_every_route_trains_even_with_equal_returns(policy, observation, monkeypatch):
    """Unlike GRPO, a group where every route has the same return still gets advantages."""
    actor = lora_actor(policy)
    group = rewarded_group(actor, observation, monkeypatch)
    for episode in group:
        for step in episode["steps"]:
            step["reward"] = 0.0
        episode["steps"][-1]["reward"] = episode["episode_return"] = 1.0
    result = ppo_update(actor, [group], adamw(actor, 1e-3), 0.2, atol=1e-5, update_epochs=1,
                        critic=make_critic(actor), check_post_update=False)
    assert result["zero_variance_groups"] == 1
    assert result["active_routes"] == 2 and result["optimizer_steps"] == 1


def test_rejects_stale_probabilities_and_inconsistent_rewards(policy, observation, monkeypatch):
    """Updates stop before changing anything when the batch does not match the policy or its returns."""
    actor = lora_actor(policy)
    group = rewarded_group(actor, observation, monkeypatch)
    before = adapter_weights(actor)
    stale = deepcopy(group)
    step = stale[0]["steps"][0]
    index = next(i for i, c in enumerate(step["token_choices"]) if len(c) > 1)
    step["token_log_probs"][index] -= 0.01
    with pytest.raises(RuntimeError, match="do not match"):
        ppo_update(actor, [stale], adamw(actor, 1e-3), 0.2, atol=1e-5, critic=make_critic(actor))
    wrong = deepcopy(group)
    wrong[0]["steps"][0]["reward"] += 0.5
    with pytest.raises(ValueError, match="do not add up"):
        ppo_update(actor, [wrong], adamw(actor, 1e-3), 0.2, atol=1e-5, critic=make_critic(actor))
    assert all(torch.equal(before[n], w) for n, w in adapter_weights(actor).items())


def test_training_command_end_to_end(policy, monkeypatch, tmp_path, capsys):
    """The real CLI with a tiny model: train PPO, resume with the saved critic, refuse misplaced flags."""
    tiny_training_setup(policy, monkeypatch, tmp_path)
    run_cli(monkeypatch, "ppo", *TRAIN_ARGS, "--no-revisits", "--value-steps", "4",
            "--batches", "1", "--output", "run")
    report = read_report(tmp_path)
    settings = report["settings"]
    assert settings["method"] == "ppo" and settings["algorithm"] == "constrained_token_ppo_gae"
    assert settings["value_steps"] == 4 and settings["gae_lambda"] == 0.95 and settings["gamma"] == 1.0
    assert settings["clip_range"] == 0.2 and settings["no_revisits"] is True
    first = report["history"][0]["update"]
    assert first["advantage_estimator"] == "gae" and first["critic"]["value_mean"] == 0.0
    assert first["critic"]["value_std"] == 0.0
    state = torch.load(tmp_path / "run/checkpoints/batch_000001/trainer_state.pt", weights_only=True)
    assert state["critic"]["steps"] == 4 and state["critic"]["count"] == first["critic"]["states"]

    run_cli(monkeypatch, "ppo", "--resume", "run", "--batches", "2")
    report = read_report(tmp_path)
    assert report["completed_batches"] == 2
    second = report["history"][1]["update"]["critic"]
    assert second["value_mean"] != 0.0 and second["value_std"] > 0

    capsys.readouterr()
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, "ppo", "--resume", "run", "--batches", "3", "--value-steps", "8")
    assert "Cannot change training settings on resume: value_steps" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, "grpo", *TRAIN_ARGS, "--gae-lambda", "0.9", "--batches", "1", "--output", "other")
    assert "unrecognized arguments: --gae-lambda" in capsys.readouterr().err
