def clipped_route_loss(current_log_probs, old_log_probs, advantage, clip_range):
    """Calculate the GSPO loss for one Wiki Game route."""
    log_ratio = (current_log_probs - old_log_probs.detach()).mean()
    ratio = log_ratio.exp()

    clipped_ratio = ratio.clamp(1 - clip_range, 1 + clip_range)
    loss = -(ratio * advantage).minimum(clipped_ratio * advantage)

    return loss, ratio
