import importlib
import json
import math
import sys
from copy import deepcopy

import pytest
import torch

from llm_policy_test import (adapter_weights, controlled_grpo_group, count_forwards, force_action,
                             lora_actor, observation, policy)
from policy.llm_policy import WikiGamePolicy
from training.grpo import grpo_update
from training.gspo import _sequence_epoch, gspo_update, route_clipped, route_objective
from training.trainer import _branch_count, group_advantages, take_step

TRAIN_ARGS = ["--tasks", "train.json", "--val-tasks", "val.json", "--distance", "2",
              "--tasks-per-batch", "1", "--rollouts", "3", "--max-clicks", "3", "--val-limit", "1",
              "--eval-every", "1", "--learning-rate", "0.05"]


def gspo_group(actor, observation, monkeypatch):
    """The controlled GRPO group, with a two-step winning route so route averaging matters."""
    group = controlled_grpo_group(actor, observation, monkeypatch)
    force_action(actor, observation, 2, monkeypatch)
    group[0]["steps"].append(actor.choose_action(observation))
    return group


def manual_sequence_loss(actor, groups, clip_range):
    """The full-graph GSPO loss written out directly from the formula."""
    rows = [(e, a) for g in groups for e, a in zip(g, group_advantages([x["episode_return"] for x in g]))]
    loss = 0
    for episode, advantage in rows:
        if advantage == 0:
            continue
        current, old = [], []
        for step in episode["steps"]:
            mask = torch.tensor([len(c) > 1 for c in step["token_choices"]])
            scores = actor.get_token_log_probs(step["prompt_ids"], step["token_ids"], step["token_choices"])
            current.append(scores[mask])
            old.append(torch.tensor(step["token_log_probs"])[mask])
        ratio = (torch.cat(current) - torch.cat(old)).mean().exp()
        loss = loss - torch.minimum(ratio * advantage,
                                    ratio.clamp(1 - clip_range, 1 + clip_range) * advantage) / len(rows)
    return loss


def first_step_gradients(actor, groups, update, monkeypatch):
    """Run one update epoch and return the adapter gradients the optimizer stepped with."""
    optimizer = torch.optim.AdamW((p for p in actor.model.parameters() if p.requires_grad), lr=1e-3, weight_decay=0)
    step_optimizer, captured = optimizer.step, {}

    def record():
        """Copy the gradients, then take the real step."""
        captured.update({n: p.grad.detach().clone() for n, p in actor.model.named_parameters() if p.grad is not None})
        step_optimizer()

    monkeypatch.setattr(optimizer, "step", record)
    result = update(actor, groups, optimizer)
    return captured, result


def tiny_graph_files(root):
    """A small graph, its distance matrix and train/val tasks where the training commands look for them."""
    articles = {
        "Start": {"title": "Start", "text": "Start page.", "outgoing": ["Middle", "Other"]},
        "Middle": {"title": "Middle", "text": "Middle page.", "outgoing": ["Goal", "Other"]},
        "Other": {"title": "Other", "text": "Other page.", "outgoing": ["Middle"]},
        "Goal": {"title": "Goal", "text": "Goal page.", "outgoing": ["Start"]},
    }
    ids = list(articles)
    rows = []
    for source in ids:
        distance, frontier = {source: 0}, [source]
        while frontier:
            following = []
            for page in frontier:
                for link in articles[page]["outgoing"]:
                    if link not in distance:
                        distance[link] = distance[page] + 1
                        following.append(link)
            frontier = following
        rows.append("".join(str(distance[t]) if t in distance else "_" for t in ids))
    (root / "data/processed").mkdir(parents=True)
    (root / "data/raw/graph").mkdir(parents=True)
    (root / "data/processed/articles.json").write_text(json.dumps(articles), encoding="utf-8")
    (root / "data/processed/article_order.json").write_text(json.dumps(ids), encoding="utf-8")
    (root / "data/raw/graph/shortest-path-distance-matrix.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    train = [{"start": "Start", "target": "Goal", "shortest_distance": 2},
             {"start": "Other", "target": "Goal", "shortest_distance": 2}]
    val = [{"start": "Goal", "target": "Middle", "shortest_distance": 2}]
    (root / "train.json").write_text(json.dumps(train), encoding="utf-8")
    (root / "val.json").write_text(json.dumps(val), encoding="utf-8")


def run_cli(monkeypatch, method, *args):
    """Run python -m training.<method> with these arguments."""
    module = importlib.import_module(f"training.{method}")
    monkeypatch.setattr(sys, "argv", [method, *args])
    module.main()


def tiny_training_setup(policy, monkeypatch, tmp_path):
    """Make the training command load the tiny test model and run in tmp_path."""
    from training import trainer
    tiny_graph_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(trainer, "WikiGamePolicy", lambda **kwargs: WikiGamePolicy(
        model=deepcopy(policy.model), tokenizer=policy.tokenizer, **kwargs))


def read_report(tmp_path):
    """The run's report.json."""
    return json.loads((tmp_path / "run/report.json").read_text(encoding="utf-8"))


def test_route_clipping_rule():
    """A route is clipped only once it moved past the range in its advantage's direction."""
    assert route_clipped(1.3, 1.0, 0.2) and not route_clipped(1.1, 1.0, 0.2)
    assert route_clipped(0.7, -1.0, 0.2) and not route_clipped(1.3, -1.0, 0.2)
    assert route_objective(1.3, 1.0, 0.2) == pytest.approx(1.2)
    assert route_objective(0.7, -1.0, 0.2) == pytest.approx(-0.8)


def test_first_epoch_gradient_equals_grpo(policy, observation, monkeypatch):
    """On-policy, every route ratio is 1, so GSPO and GRPO compute the same gradient."""
    actor = lora_actor(policy)
    group = gspo_group(actor, observation, monkeypatch)
    constant = deepcopy(group)
    for episode in constant:
        episode["episode_return"] = 0.0
    groups = [group, constant]
    grpo_actor = WikiGamePolicy(model=deepcopy(actor.model), tokenizer=policy.tokenizer)
    options = dict(max_grad_norm=1e9, atol=1e-5, check_post_update=False)
    expected, grpo_result = first_step_gradients(
        grpo_actor, deepcopy(groups), lambda a, g, o: grpo_update(a, g, o, **options), monkeypatch)
    actual, result = first_step_gradients(
        actor, groups, lambda a, g, o: gspo_update(a, g, o, 0.05, **options), monkeypatch)
    assert expected and expected.keys() == actual.keys()
    for name in expected:
        assert torch.allclose(actual[name], expected[name], atol=1e-6, rtol=1e-5), name
    assert result["loss"] == pytest.approx(grpo_result["loss"], abs=1e-6)
    assert result["first_epoch"]["ratio_min"] == pytest.approx(1, abs=1e-5)
    assert result["first_epoch"]["clipped_routes"] == 0
    assert result["routes"] == 4 and result["active_routes"] == 2 and result["zero_variance_groups"] == 1
    assert result["initial_probability_checks_passed"] and result["optimizer_steps"] == 1


@pytest.mark.parametrize("clip_range", [0.5, 0.01])
def test_second_epoch_equals_manual_sequence_step(policy, observation, monkeypatch, clip_range):
    """Epoch 2 matches the GSPO formula written out by hand, with a loose and a tight range."""
    first = lora_actor(policy)
    group = gspo_group(first, observation, monkeypatch)
    second = WikiGamePolicy(model=deepcopy(first.model), tokenizer=policy.tokenizer)
    make = lambda actor: torch.optim.AdamW(
        (p for p in actor.model.parameters() if p.requires_grad), lr=0.05, weight_decay=0)
    result = gspo_update(first, [group], make(first), clip_range, max_grad_norm=1e9, atol=1e-5,
                         check_post_update=True, update_epochs=2)

    reference_optimizer = make(second)
    gspo_update(second, [deepcopy(group)], reference_optimizer, clip_range, max_grad_norm=1e9, atol=1e-5,
                check_post_update=False, update_epochs=1)
    second.model.train()
    loss = manual_sequence_loss(second, [group], clip_range)
    loss.backward()
    stepped = any(p.grad is not None and p.grad.abs().sum() > 0 for p in second.model.parameters() if p.requires_grad)
    if stepped:
        reference_optimizer.step()
    second.model.eval()
    later = result["later_epochs"]
    assert later and later[0]["loss"] == pytest.approx(loss.item(), abs=1e-6)
    assert later[0]["optimizer_step_applied"] == stepped
    expected, actual = adapter_weights(second), adapter_weights(first)
    for name in expected:
        assert torch.allclose(actual[name], expected[name], atol=1e-6, rtol=1e-5), name
    if clip_range == 0.01:
        assert later[0]["clipped_routes"] >= 1
    else:
        assert later[0]["clipped_routes"] == 0
    assert result["post_update_route_ratio"] is not None
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert not first.model.training


def test_clipping_drops_whole_routes(policy, observation, monkeypatch):
    """With every token pushed e^0.5 higher, the positive route is clipped and the negative kept."""
    actor = lora_actor(policy)
    group = gspo_group(actor, observation, monkeypatch)
    for episode in group:
        for step in episode["steps"]:
            step["token_log_probs"] = [x - 0.5 if len(c) > 1 else x
                                       for x, c in zip(step["token_log_probs"], step["token_choices"])]
    advantages = group_advantages([e["episode_return"] for e in group])
    active = [(e, a, _branch_count(e)) for e, a in zip(group, advantages)]
    trainable = [p for p in actor.model.parameters() if p.requires_grad]
    frozen = [(p, p._version) for p in actor.model.parameters() if not p.requires_grad]
    actor.model.train()
    stats = _sequence_epoch(actor, active, len(group), trainable, 0.2, None, "test")
    assert stats["clipped_routes"] == 1 and stats["clipped_fraction"] == 0.5
    assert stats["clipped_tokens"] == active[0][2]
    assert stats["ratio_min"] == pytest.approx(math.exp(0.5), abs=1e-4)
    assert stats["ratio_max"] == pytest.approx(math.exp(0.5), abs=1e-4)
    assert any(p.grad is not None for p in trainable)
    for p in trainable:
        p.grad = None
    stats = _sequence_epoch(actor, active[:1], len(group), trainable, 0.2, None, "test")
    assert stats["clipped_fraction"] == 1 and all(p.grad is None for p in trainable)
    optimizer = torch.optim.AdamW(trainable, lr=1e-3)
    before = [p.detach().clone() for p in trainable]
    assert not take_step(optimizer, trainable, frozen, 1e9, stats)
    assert all(torch.equal(p.detach(), b) for p, b in zip(trainable, before))
    actor.model.eval()


def test_rejects_stale_behavior_probabilities(policy, observation, monkeypatch):
    """A recorded probability that the current weights do not reproduce stops the update."""
    actor = lora_actor(policy)
    group = gspo_group(actor, observation, monkeypatch)
    step = group[0]["steps"][0]
    index = next(i for i, c in enumerate(step["token_choices"]) if len(c) > 1)
    step["token_log_probs"][index] -= 0.01
    optimizer = torch.optim.AdamW((p for p in actor.model.parameters() if p.requires_grad), lr=1e-3)
    before = adapter_weights(actor)
    with pytest.raises(RuntimeError, match="do not match"):
        gspo_update(actor, [group], optimizer, 0.05, atol=1e-5)
    assert all(torch.equal(before[n], w) for n, w in adapter_weights(actor).items())


def test_one_forward_pass_per_step_and_epoch(policy, observation, monkeypatch):
    """GSPO costs the same forward passes as GRPO: one per step per epoch, plus the post check."""
    actor = lora_actor(policy)
    group = gspo_group(actor, observation, monkeypatch)
    steps = sum(any(len(c) > 1 for c in s["token_choices"]) for e in group for s in e["steps"])
    optimizer = torch.optim.AdamW((p for p in actor.model.parameters() if p.requires_grad), lr=1e-4)
    calls, hook = count_forwards(actor.model)
    try:
        result = gspo_update(actor, [group], optimizer, 0.5, max_grad_norm=1e9, atol=1e-5,
                             check_post_update=True, update_epochs=2)
    finally:
        hook.remove()
    assert result["optimizer_steps"] == 2
    assert len(calls) == 3 * steps


def test_training_command_end_to_end(policy, monkeypatch, tmp_path, capsys):
    """The real CLI with a tiny model: refuse a missing clip range, train, resume, refuse another method."""
    tiny_training_setup(policy, monkeypatch, tmp_path)
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, "gspo", *TRAIN_ARGS, "--batches", "1", "--output", "run")
    assert "choose --clip-range explicitly" in capsys.readouterr().err

    run_cli(monkeypatch, "gspo", *TRAIN_ARGS, "--clip-range", "0.05", "--no-revisits",
            "--batches", "1", "--output", "run")
    report = read_report(tmp_path)
    settings = report["settings"]
    assert settings["method"] == "gspo" and settings["clip_range"] == 0.05 and settings["no_revisits"] is True
    assert settings["algorithm"] == "constrained_route_gspo"
    assert report["history"][0]["update"]["ratio_level"] == "route"
    assert report["history"][0]["validation"] is not None

    run_cli(monkeypatch, "gspo", "--resume", "run", "--batches", "2")
    report = read_report(tmp_path)
    assert report["completed_batches"] == 2
    assert all(row["update"]["ratio_level"] == "route" for row in report["history"])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, "grpo", "--resume", "run", "--batches", "3")
    assert "trained with GSPO; resume it with python -m training.gspo" in capsys.readouterr().err


def test_grpo_training_command_uses_token_ratios(policy, monkeypatch, tmp_path):
    """python -m training.grpo trains GRPO, and runs saved before methods were recorded resume as GRPO."""
    tiny_training_setup(policy, monkeypatch, tmp_path)
    run_cli(monkeypatch, "grpo", *TRAIN_ARGS, "--batches", "1", "--output", "run")
    report = read_report(tmp_path)
    assert report["settings"]["method"] == "grpo" and report["settings"]["algorithm"] == "constrained_token_grpo"
    assert "ratio_level" not in report["history"][0]["update"]

    checkpoint = tmp_path / "run/checkpoints/batch_000001/trainer_state.pt"
    state = torch.load(checkpoint, weights_only=False)
    del state["progress"]["settings"]["method"]
    torch.save(state, checkpoint)
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, "ppo", "--resume", "run", "--batches", "2")
    run_cli(monkeypatch, "grpo", "--resume", "run", "--batches", "2")
    assert read_report(tmp_path)["completed_batches"] == 2
