"""``--use-history``: the encoder also reads the best points the source evaluated
before the switch, not only its current state."""

import math

import numpy as np
import torch

from algorithm_translation.models.encoder import StateEncoder
from algorithm_translation.models.norm import NormContext
from algorithm_translation.rl.env import TranslationEnv
from algorithm_translation.rl.grpo import GRPOConfig, train_grpo
from algorithm_translation.rl.policy import ActorCritic
from algorithm_translation.runs import make_optimizer, problem_cfg
from algorithm_translation.state.canonical import (
    HISTORY_X,
    HISTORY_Y,
    augment_native,
    best_history,
    collate,
    history_size,
    resample_population,
    to_canonical,
)
from algorithm_translation.suite import IOHSuite, build_problem_ids
from algorithm_translation.train_loop import load_translator, translator_meta


def test_best_history_keeps_the_best_points_and_cycles_to_size():
    rng = np.random.default_rng(0)
    d = 2
    k = history_size(d)
    x = rng.normal(size=(3 * k, d))
    y = rng.normal(size=3 * k)
    y[5] = np.inf  # never selected
    hx, hy = best_history(list(x), list(y), d)
    want = np.argsort(y)[:k]
    assert np.array_equal(hy, y[want]) and np.array_equal(hx, x[want])

    hx, hy = best_history(list(x[:3]), list(y[:3]), d)  # fewer than K: cycled
    assert hx.shape == (k, d) and hy.shape == (k,)
    assert set(hy.tolist()) == set(np.sort(y[:3]).tolist())
    assert best_history([], [], d) is None


def _source_state(algo="CMAES", d=3, fe=120):
    problem = IOHSuite().get_problem(build_problem_ids({1}, dims=[d], instances=[1])[0])
    opt = make_optimizer(algo, problem_cfg(problem), max_fe=fe, target_fe=fe, seed=0)
    opt.optimize()
    return opt, augment_native(opt, d)


def test_history_is_side_data_of_the_source_state():
    opt, native = _source_state()
    d = 3
    s = to_canonical("CMAES", native)
    assert s.aux[HISTORY_X].shape == (history_size(d), d)
    assert math.isclose(float(s.aux[HISTORY_Y][0]), min(opt.y_history), rel_tol=1e-6)
    # Not per-individual: resizing the population leaves it alone.
    small = resample_population(s, 3, np.random.default_rng(0))
    assert torch.equal(small.aux[HISTORY_X], s.aux[HISTORY_X])
    assert collate([s, s]).aux[HISTORY_Y].shape == (2, history_size(d))


def test_encoder_reads_history_only_when_enabled():
    _, native = _source_state()
    s = collate([to_canonical("CMAES", native)])
    ctx = NormContext.from_shared(s.positions, s.values)
    other = collate([to_canonical("CMAES", native)])
    other.aux[HISTORY_X] = other.aux[HISTORY_X] + 1.0

    torch.manual_seed(0)
    plain = StateEncoder("CMAES", hidden=32, n_layers=1).eval()
    with torch.no_grad():
        assert torch.equal(plain(s, ctx).global_vec, plain(other, ctx).global_vec)

    torch.manual_seed(0)
    enc = StateEncoder("CMAES", hidden=32, n_layers=1, use_history=True).eval()
    with torch.no_grad():
        z = enc(s, ctx)
        assert not torch.allclose(z.global_vec, enc(other, ctx).global_vec)
        # Invariant to the order of the history points.
        perm = collate([to_canonical("CMAES", native)])
        idx = torch.randperm(perm.aux[HISTORY_X].shape[1])
        perm.aux[HISTORY_X] = perm.aux[HISTORY_X][:, idx]
        perm.aux[HISTORY_Y] = perm.aux[HISTORY_Y][:, idx]
        assert torch.allclose(z.global_vec, enc(perm, ctx).global_vec, atol=1e-5)


def test_checkpoint_keeps_the_option(tmp_path):
    ac = ActorCritic("PSO", "CMAES", hidden=32, n_layers=1, use_history=True)
    path = tmp_path / "m.pt"
    torch.save({"state_dict": ac.translator.state_dict(), **translator_meta(ac.translator)}, path)
    pair = load_translator(str(path))
    assert pair.use_history and pair.encoders["PSO"].use_history


def test_training_with_history_runs():
    pids = build_problem_ids({1, 2}, dims=[2], instances=[1])
    env = TranslationEnv(
        "PSO", "CMAES", pids, IOHSuite(), fe_multiplier=200, n_individuals=12, seed=0
    )
    ac = ActorCritic("PSO", "CMAES", hidden=32, n_layers=1, use_history=True)
    cfg = GRPOConfig(
        updates=1, groups_per_update=2, group_size=3, epochs=1, minibatch_size=8, log_every=0
    )
    row = train_grpo(ac, [env], cfg).history[0]
    assert math.isfinite(row["policy_loss"]) and row["n_samples"] == 6
