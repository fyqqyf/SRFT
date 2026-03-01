import numpy as np
import torch
from collections import defaultdict

import verl.utils.torch_functional as verl_F


def compute_token_on_off_policy_loss(
    old_log_prob,
    log_prob,
    entropy,
    advantages,
    eos_mask,
    cliprange,
    clip_upper_bound,
    prefix_mask,
    off_max_clip=None,
    off_min_clip=None,
    all_max_clip=None,
    off_policy_reshape="no_reshape",
    on_policy_reshape="no_reshape",
    target_probs=None,
):
    """Adapted from https://github.com/huggingface/trl/blob/main/trl/trainer/ppo_trainer.py#L1122

    Args:
        old_log_prob: `(torch.Tensor)`
            shape: (bs, response_length)
        log_prob: `(torch.Tensor)`
            shape: (bs, response_length)
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        eos_mask: `(torch.Tensor)`
            shape: (bs, response_length)
        cliprange: (float)
            The clip range used in PPO. See https://arxiv.org/abs/1707.06347
        prefix_mask: `(torch.Tensor)`
            shape: (bs, response_length)

    Returns:
        pg_loss: `a scalar torch.Tensor`
            policy gradient loss computed via PPO
        pg_clipfrac: (float)
            a float number indicating the fraction of policy gradient loss being clipped

    """

    # compute on-policy loss
    negative_approx_kl = log_prob - old_log_prob
    ppo_kl = verl_F.masked_mean(-negative_approx_kl, eos_mask)

    if on_policy_reshape == "no_reshape":
        ratio = torch.exp(negative_approx_kl)  # [bsz, l]
    elif on_policy_reshape == "p_div_p_0.1":
        prob = torch.exp(log_prob)
        old_prob = torch.exp(old_log_prob)
        f_prob = prob / (prob + 0.1)
        f_old_prob = old_prob / (old_prob + 0.1)
        ratio = f_prob / f_old_prob
    else:
        raise ValueError(f"Invalid on_policy_reshape: {on_policy_reshape}")

    # Split on-policy calculation based on advantage sign
    pos_adv_mask = (advantages > 0) & (~prefix_mask) & eos_mask
    neg_adv_mask = (advantages <= 0) & (~prefix_mask) & eos_mask

    # upper_bound = max(clip_upper_bound, 1.0 + cliprange)
    # if upper_bound == clip_upper_bound:
    # print('clip upper bound is used: ', clip_upper_bound)
    on_pg_clipfrac = torch.tensor(0.0)

    # For positive advantages
    on_policy_losses = -advantages * ratio

    pos_loss = verl_F.masked_mean(on_policy_losses, pos_adv_mask)
    if pos_loss.isnan().item() is True:
        pos_loss = torch.tensor(0.0)

    # For negative advantages
    neg_loss = verl_F.masked_mean(on_policy_losses, neg_adv_mask)
    if neg_loss.isnan().item() is True:
        neg_loss = torch.tensor(0.0)

    # compute off-policy loss
    if target_probs is None:
        off_ratio = torch.exp(log_prob)  # [bsz, l]
        if off_policy_reshape == "no_reshape":
            pass
        elif off_policy_reshape == "p_div_p_0.1":
            off_ratio = off_ratio / (off_ratio + 0.1)
        else:
            raise ValueError(f"Invalid off_policy_reshape: {off_policy_reshape}")
    else:
        assert target_probs.shape == log_prob.shape
        off_ratio = torch.exp(log_prob) / (target_probs + 1e-6)
        # off_ratio[log_prob == 0] = 0
        off_ratio = off_ratio * prefix_mask
        # assert ((target_probs > 0) == prefix_mask).all()

    # clip off-policy ratio
    if off_max_clip is not None:
        off_ratio = torch.clamp(off_ratio, max=off_max_clip)
        off_ratio_max_clip_frac = verl_F.masked_mean(
            (off_ratio == off_max_clip).float(), prefix_mask * eos_mask
        )
    else:
        off_ratio_max_clip_frac = torch.tensor(0.0)

    if off_min_clip is not None:
        off_ratio = torch.clamp(off_ratio, min=off_min_clip)
        off_ratio_min_clip_frac = verl_F.masked_mean(
            (off_ratio == off_min_clip).float(), prefix_mask * eos_mask
        )
    else:
        off_ratio_min_clip_frac = torch.tensor(0.0)

    off_ratio_mean = verl_F.masked_mean(off_ratio, prefix_mask * eos_mask)
    if off_ratio_mean.isnan().any().item():
        off_ratio_mean = torch.tensor(0.0)

    off_pg_losses = -advantages * off_ratio

    off_pg_loss = (off_pg_losses * (prefix_mask * eos_mask)).sum() / eos_mask.shape[-1]
    if off_pg_loss.isnan().item() is True:
        off_pg_loss = torch.tensor(0.0)
    off_pg_clipfrac = torch.tensor(0.0)

    # Combine losses for all tokens
    prefix_mask = prefix_mask.float()

    # For on-policy tokens:
    # - Use entropy weight loss for positive advantages
    # - Use on-policy PG loss for negative advantages
    pos_entropy_exp_coeff = 0.1 * (entropy).exp().detach()
    on_policy_losses = (
        pos_entropy_exp_coeff * pos_loss * pos_adv_mask.float()
        + neg_loss * neg_adv_mask.float()
    )

    # Combine on-policy and off-policy losses
    pg_losses = off_pg_losses * prefix_mask + on_policy_losses * (1 - prefix_mask)

    # log on/off probs
    off_policy_probs = torch.exp(log_prob)
    off_policy_prob = verl_F.masked_mean(off_policy_probs, prefix_mask * eos_mask)
    if off_policy_prob.isnan().item() is True:
        off_policy_prob = torch.tensor(0.0)
    on_policy_probs = torch.exp(old_log_prob)
    on_policy_prob = verl_F.masked_mean(on_policy_probs, (1.0 - prefix_mask) * eos_mask)
    if on_policy_prob.isnan().item() is True:
        on_policy_prob = torch.tensor(0.0)

    if all_max_clip is not None:
        p_on = torch.exp(log_prob)
        p_on_mask = (p_on <= all_max_clip).float()
        eos_mask = eos_mask * p_on_mask
        pg_losses = pg_losses * p_on_mask

    pg_loss = (pg_losses * eos_mask).sum() / eos_mask.shape[-1]
    print(f"no token mean: mean normalization {eos_mask.shape[-1]}")

    entropy_exp_coeff = entropy.exp().detach()
    sft_loss = ((- entropy_exp_coeff * log_prob) * (prefix_mask * eos_mask)).sum() / eos_mask.shape[-1]
    if sft_loss.isnan().item() is True:
        sft_loss = torch.tensor(0.0)

    return {
        "pg_loss": pg_loss,
        "off_pg_loss": off_pg_loss,
        "pos_loss": pos_loss,
        "neg_loss": neg_loss,
        "sft_loss": sft_loss,
        "off_pg_clipfrac": off_pg_clipfrac,
        "on_pg_clipfrac": on_pg_clipfrac,
        "ppo_kl": ppo_kl,
        "off_policy_prob": off_policy_prob,
        "on_policy_prob": on_policy_prob,
        "off_ratio_mean": off_ratio_mean,
        "off_ratio_max_clip_frac": off_ratio_max_clip_frac,
        "off_ratio_min_clip_frac": off_ratio_min_clip_frac,
        "pos_adv_ratio": verl_F.masked_mean(
            pos_adv_mask.float(), (1.0 - prefix_mask) * eos_mask
        ),
    }
