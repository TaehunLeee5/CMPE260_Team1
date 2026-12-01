import math
from statistics import mean, median
from time import perf_counter

import torch
from tqdm import tqdm

from training.grpo import _step_branch_scores, prepare_update

NONFINITE = "A route probability ratio became nonfinite; optimizer was not stepped."


def route_clipped(ratio, advantage, clip_range):
    """True when clipping removes the route's gradient.

    That happens when the route already moved far enough in its advantage's
    direction: A > 0 and s > 1 + eps, or A < 0 and s < 1 - eps.
    """
    return (advantage > 0 and ratio > 1 + clip_range) or (advantage < 0 and ratio < 1 - clip_range)


def route_objective(ratio, advantage, clip_range):
    """The clipped GSPO objective of one route: min(s A, clip(s, 1 - eps, 1 + eps) A)."""
    return min(ratio * advantage, min(max(ratio, 1 - clip_range), 1 + clip_range) * advantage)


def _route_gradient(policy, episode, check_atol, progress):
    """Leave grad(sum of log q over the route's decision tokens) in .grad.

    Steps are scored and backpropagated one at a time, as in GRPO, so memory stays
    the same. Returns (mean of log q - log q_old, max |log q - log q_old|). With
    check_atol, every token must match its recorded probability (first epoch).
    """
    differences = []
    for step in episode["steps"]:
        branches = _step_branch_scores(policy, step)
        if not branches:
            continue
        total = 0
        for current, old in branches:
            difference = current.detach().item() - old
            if not math.isfinite(difference):
                raise RuntimeError(NONFINITE)
            if check_atol is not None and abs(difference) > check_atol:
                raise RuntimeError("Behavior log probabilities do not match: collect fresh rollouts "
                                   "with unchanged weights and masks.")
            differences.append(difference)
            total = total + current
        total.backward()
        progress.update(len(branches))
    return mean(differences), max(abs(d) for d in differences)


def _sequence_epoch(policy, active, routes, trainable, clip_range, check_atol, description):
    """Accumulate one epoch's GSPO gradient in .grad and return its statistics.

    For route i with decision tokens D_i, s_i = exp(mean over D_i of log q - log q_old),
    and the loss is -(1/N) sum_i min(s_i A_i, clip(s_i) A_i) over all N routes
    (zero-advantage routes count in N, as in GRPO). s_i is only known once all of a
    route's steps are scored, so each route's gradient of sum log q is gathered on its
    own, then scaled by -A_i s_i / (|D_i| N), or dropped if the route is clipped, and
    added to the batch gradient. This needs no extra forward passes compared with GRPO.
    """
    stats = {"loss": 0.0, "routes": len(active), "branch_tokens": 0, "clipped_routes": 0,
             "clipped_tokens": 0, "max_abs_log_prob_error": 0.0}
    ratios, log_ratios = [], []
    with tqdm(total=sum(count for _, _, count in active), desc=description, unit="token") as progress:
        for episode, advantage, count in active:
            batch_grads = [p.grad for p in trainable]
            for p in trainable:
                p.grad = None
            log_ratio, max_error = _route_gradient(policy, episode, check_atol, progress)
            ratio = math.exp(log_ratio)
            if not math.isfinite(ratio):
                raise RuntimeError(NONFINITE)
            clipped = route_clipped(ratio, advantage, clip_range)
            weight = 0.0 if clipped else -advantage * ratio / (count * routes)
            for p, before in zip(trainable, batch_grads):
                route = p.grad
                if route is None or weight == 0.0:
                    p.grad = before
                else:
                    route.mul_(weight)
                    p.grad = route if before is None else before.add_(route)
            stats["loss"] -= route_objective(ratio, advantage, clip_range) / routes
            stats["branch_tokens"] += count
            stats["clipped_routes"] += clipped
            stats["clipped_tokens"] += count if clipped else 0
            stats["max_abs_log_prob_error"] = max(stats["max_abs_log_prob_error"], max_error)
            ratios.append(ratio)
            log_ratios.append(abs(log_ratio))
    ordered = sorted(log_ratios)
    stats.update(clipped_fraction=stats["clipped_routes"] / len(active),
                 clipped_token_fraction=stats["clipped_tokens"] / stats["branch_tokens"],
                 ratio_mean=mean(ratios), ratio_min=min(ratios), ratio_max=max(ratios),
                 abs_log_ratio_median=median(log_ratios),
                 abs_log_ratio_p90=ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))],
                 abs_log_ratio_max=ordered[-1])
    return stats


def _step(optimizer, trainable, frozen, max_grad_norm, stats):
    """Clip the gradient norm, then step if it is nonzero. Returns whether a step was taken.

    A zero gradient (every active route clipped) takes no step, because AdamW would
    still move the weights from its momentum.
    """
    if any(p.grad is not None for p, _ in frozen):
        raise RuntimeError("A frozen base parameter received a gradient.")
    if all(p.grad is None for p in trainable):
        stats["gradient_norm_before_clipping"] = 0.0
        return False
    norm = torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm, error_if_nonfinite=True)
    stats["gradient_norm_before_clipping"] = norm.item()
    if norm.item() == 0:
        return False
    optimizer.step()
    if not all(p._version == before for p, before in frozen) or not all(torch.isfinite(p).all() for p in trainable):
        raise RuntimeError("Frozen weights changed or adapter values became nonfinite.")
    return True


def gspo_update(policy, groups, optimizer, clip_range, max_grad_norm=1.0, atol=1e-4,
                *, check_post_update=True, min_advantage_std=None, update_epochs=1):
    """GSPO counterpart of grpo_update: one clipped probability ratio per route.

    Groups, returns, advantages, decision tokens and the report format are shared with
    GRPO. The first epoch runs on the policy that collected the routes, so every
    recorded probability must be reproduced within atol, every s_i = 1, and the
    gradient equals GRPO's; the methods differ from the second epoch on. With
    check_post_update, the route ratios after the last step are also reported.
    """
    started = perf_counter()
    trainable, rows, active, result = prepare_update(
        policy, groups, optimizer, clip_range, max_grad_norm, update_epochs, min_advantage_std)
    result.update(ratio_level="route", first_epoch=None, post_update_route_ratio=None)
    if not active:
        result["skip_reason"] = "No nonzero advantages with trainable token choices."
        return result
    frozen = [(p, p._version) for p in policy.model.parameters() if not p.requires_grad]
    initial = [p.detach().clone() for p in trainable]
    try:
        for epoch in range(1, update_epochs + 1):
            epoch_started = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            policy.model.train()
            stats = _sequence_epoch(policy, active, len(rows), trainable, clip_range,
                                    check_atol=atol if epoch == 1 else None,
                                    description=f"GSPO epoch {epoch} gradients")
            stats["epoch"] = epoch
            stepped = _step(optimizer, trainable, frozen, max_grad_norm, stats)
            stats["optimizer_step_applied"] = stepped
            stats["seconds"] = perf_counter() - epoch_started
            optimizer.zero_grad(set_to_none=True)
            if epoch == 1:
                result["first_epoch"] = stats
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
                    stats["skip_reason"] = "Every active route was clipped, so the gradient is zero."
                result["later_epochs"].append(stats)
                if not stepped:
                    break
                result["optimizer_steps"] += 1
        result["adapters_changed"] = any(not torch.equal(p.detach(), before) for p, before in zip(trainable, initial))
        result["base_parameter_versions_unchanged"] = all(p._version == before for p, before in frozen)
        result["timings"]["gradient_seconds"] = perf_counter() - started
        if not check_post_update or not result["optimizer_step_applied"]:
            return result
        policy.model.eval()
        checking_started = perf_counter()
        ratios = []
        with torch.no_grad():
            for episode, _, _ in active:
                differences = [current.item() - old for step in episode["steps"]
                               for current, old in _step_branch_scores(policy, step)]
                ratio = math.exp(mean(differences))
                if not math.isfinite(ratio):
                    raise RuntimeError("A post-update route ratio is nonfinite.")
                ratios.append(ratio)
        result["post_update_route_ratio"] = {
            "mean": mean(ratios), "min": min(ratios), "max": max(ratios),
            "fraction_outside_clip_range": mean(not 1 - clip_range <= r <= 1 + clip_range for r in ratios),
        }
        result["timings"]["post_check_seconds"] = perf_counter() - checking_started
        return result
    finally:
        optimizer.zero_grad(set_to_none=True)
        policy.model.eval()
