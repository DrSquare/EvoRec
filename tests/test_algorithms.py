"""Correctness of the algorithms on cases with a known answer."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from sklearn.metrics import ndcg_score
from sklearn.metrics.pairwise import cosine_similarity

from evorec import causal, metrics
from evorec.ann import IVFIndex
from evorec.cf import ItemKNN, Similarity, shrink
from evorec.choice import fit_logit, fit_title_appeal, logit_probabilities, sample_choice_sets
from evorec.cold_start import run_bandit
from evorec.fm import FactorizationMachine, pairwise_linear, pairwise_naive
from evorec.funnel import STAGES, Trace, loss_report, select_diverse, stage_of_loss
from evorec.mf import BPRMF, ImplicitALS
from evorec.scaling import ceiling_interval, fit_power_law
from evorec.semantic_id import Beams, CodeTrie, ResidualQuantizer, rerank_with_reward
from evorec.sequence import multi_token_weights, sampled_softmax_loss
from evorec.serving import make_queries, procrustes_align
from evorec.two_tower import StreamingFrequency, TwoTowerRecommender, in_batch_loss

# ---- metrics


def test_ndcg_matches_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y, s = rng.integers(0, 2, 30), rng.normal(size=30)
        if y.sum() == 0:
            continue
        ours = metrics.ndcg_at_k(np.argsort(-s).tolist(), np.flatnonzero(y).tolist(), 10)
        assert ours == pytest.approx(ndcg_score(y[None], s[None], k=10))
        assert metrics.graded_ndcg_at_k(y, s, 10) == pytest.approx(ours)


def test_constant_scores_get_the_average_rank():
    r = metrics.rank_of(np.zeros((3, 101)), np.array([0, 50, 100]))
    assert (r == 51).all()


def test_sampled_metrics_reverse_the_order():
    n, rng = 10_000, np.random.default_rng(0)
    steady, sharp = np.full(500, 300), np.r_[np.full(50, 2), np.full(450, 5000)]

    def recall(rank):
        return (1 + rng.hypergeometric(rank - 1, n - rank, 100) <= 10).mean()

    assert (sharp <= 10).mean() > (steady <= 10).mean()
    assert recall(sharp) < recall(steady)


def test_ties_go_to_the_lower_index():
    """Also when the tie straddles position k, where a partition alone picks arbitrary titles."""
    assert metrics.top_k(np.zeros(1000), 5).tolist() == [[0, 1, 2, 3, 4]]
    rng = np.random.default_rng(0)
    for k in (1, 7, 50, 99, 100, 150):
        s = rng.integers(0, 4, (200, 100)).astype(float)
        s[rng.random(s.shape) < 0.2] = -np.inf
        expect = np.argsort(-s, axis=1, kind="stable")[:, :k]
        assert np.array_equal(metrics.top_k(s, k), expect)


def test_sampled_negatives_come_from_the_candidates():
    s = np.full((1, 100), -np.inf)
    s[0, :12] = np.arange(12.0)  # titles 0 to 11 are candidates, the others are hidden
    rng = np.random.default_rng(0)
    r = [metrics.sampled_rank_of(s, np.array([0]), 5, rng)[0] for _ in range(50)]
    assert r == [6.0] * 50  # every candidate beats title 0
    assert metrics.sampled_rank_of(s, np.array([0]), 50, rng)[0] == 12  # only 11 others exist


def test_reward_selection_skips_titles_that_the_reward_forbids():
    beams = Beams(np.zeros((1, 4, 1), int), np.zeros((1, 4)), np.array([[3, 1, 2, -1]]))

    def reward(q, items):
        return np.where(items == 1, -np.inf, items.astype(float))

    assert rerank_with_reward(beams, reward, 3).tolist() == [[3, 2, -1]]


def test_duplicate_recommendations_are_rejected():
    with pytest.raises(ValueError, match="duplicates"):
        metrics.recall_at_k([1, 1, 2], [1], 3)


# ---- collaborative filtering and matrix factorization


def test_item_knn_equals_cosine():
    rng = np.random.default_rng(0)
    r = csr_matrix((rng.random((40, 12)) < 0.3).astype(float))
    knn = ItemKNN(n_neighbors=12, shrinkage=0).fit_matrix(r)
    s = cosine_similarity(r.T.toarray())
    np.fill_diagonal(s, 0)
    assert np.allclose(knn.s.toarray(), s)
    assert np.allclose(knn.score_history(r[:5]), r[:5].toarray() @ s)


def test_normalized_binary_scores_are_all_one():
    rng = np.random.default_rng(0)
    r = csr_matrix((rng.random((40, 12)) < 0.3).astype(float))
    s = ItemKNN(12, 0, normalize=True).fit_matrix(r).score_history(r)
    assert np.allclose(s[s > 0], 1.0)


def test_shrinkage():
    assert shrink(Similarity(1.0, 2), 8) == pytest.approx(0.2)


def test_implicit_als_reaches_a_stationary_point(small_split):
    t = small_split.train
    m = ImplicitALS(n_factors=4, n_iter=100).fit(t)
    r = t.matrix().toarray()
    c = 1 + m.alpha * r
    grad = 2 * ((c * (m.p @ m.q.T - r)).T @ m.p + m.l2 * m.q)
    # The title factors were solved last, so this gradient must vanish exactly.
    assert np.abs(grad).max() < 1e-6 * np.abs(c.T @ m.p).max()


def test_bpr_learns_to_rank_plays_first(small_split):
    t = small_split.train
    m = BPRMF(n_factors=8, n_epochs=40).fit(t)
    r = t.matrix().toarray() > 0
    s = m.p @ m.q.T + m.b
    auc = [(s[u][r[u]][:, None] > s[u][~r[u]][None]).mean() for u in range(t.n_users) if r[u].any()]
    assert np.mean(auc) > 0.85


def test_fm_linear_time_identity():
    torch.manual_seed(0)
    v, x = torch.randn(9, 4, dtype=torch.double), torch.randn(5, 9, dtype=torch.double)
    assert torch.allclose(pairwise_naive(v, x), pairwise_linear(v, x))


def test_pair_dummies_fall_back_to_main_effects_for_an_unseen_pair():
    import numpy as np

    from evorec.fm import fit_pair_dummies

    x = np.array([[0, 2], [0, 3], [1, 2]] * 5)
    predict = fit_pair_dummies(x, np.array([1.0, 2.0, 3.0] * 5), 4, l2=0.1)
    seen, unseen = predict.design([[0, 3]])[0], predict.design([[1, 3]])[0]
    pair_column = np.flatnonzero(unseen - (unseen * seen) > 0)  # columns that only (1, 3) uses
    assert predict.beta[pair_column[-1]] == 0.0  # its own dummy: no data, so exactly zero
    main = predict.beta[0] + predict.beta[1 + 1] + predict.beta[1 + 3]
    assert predict([[1, 3]])[0] == pytest.approx(main)


def test_fm_with_two_ids_is_biased_mf():
    fm = FactorizationMachine(7, 3, init_scale=1.0)
    torch.nn.init.normal_(fm.linear.weight)
    u, i = torch.tensor([0, 2]), torch.tensor([4, 6])
    w, v = fm.linear.weight.squeeze(-1), fm.factors.weight
    assert torch.allclose(fm(torch.stack([u, i], 1)), fm.bias + w[u] + w[i] + (v[u] * v[i]).sum(-1))


# ---- choice model and two towers


def test_iia():
    s = np.array([0.8, 0.5, 0.1])
    a, b = logit_probabilities(s), logit_probabilities(np.append(s, 0.8))
    assert a[0] / a[1] == pytest.approx(b[0] / b[1])


def test_sampled_logit_needs_the_correction():
    rng = np.random.default_rng(1)
    n, items = 6000, 400
    beta, x = np.array([1.0, 0.8]), rng.normal(size=(items, 2))
    taste = rng.normal(size=(n, 1))
    z = np.stack([taste * x[:, 0], np.broadcast_to(x[:, 1], (n, items))], -1)
    chosen = (z @ beta + rng.gumbel(size=(n, items))).argmax(1)
    q = np.exp(0.8 * x[:, 1])
    q /= q.sum()
    sets = sample_choice_sets(chosen, q, 30, rng)
    zs = z[np.arange(n)[:, None], sets]
    right, wrong = fit_logit(zs, np.log(q[sets])), fit_logit(zs)
    assert np.abs(right.beta - beta).max() < 4 * right.stderr.max()
    assert abs(wrong.beta[1] - beta[1]) > 0.5


def test_kept_copies_are_the_exact_correction():
    """Estimates from in-batch negatives with known sampling rates, copies kept or masked."""
    rng = np.random.default_rng(0)
    items, batch, beta = 300, 512, np.array([1.0, 1.5])
    x = rng.normal(size=(items, 2))
    taste = rng.normal(size=(batch * 12, 1))
    z = np.stack([taste * x[:, 0], np.broadcast_to(x[:, 1], (len(taste), items))], -1)
    chosen = (z @ beta + rng.gumbel(size=z.shape[:2])).argmax(1)
    wide = np.stack([rng.normal(size=(20_000, 1)) * x[:, 0], np.tile(x[:, 1], (20_000, 1))], -1)
    q = logit_probabilities(wide @ beta).mean(0)
    start = np.arange(len(chosen)) // batch * batch
    sets = chosen[start[:, None] + (np.arange(batch) + np.arange(len(chosen))[:, None]) % batch]
    zs, off = z[np.arange(len(chosen))[:, None], sets], np.log(q[sets])
    copies = sets == chosen[:, None]
    copies[:, 0] = False
    kept = fit_logit(zs, off).beta
    masked = fit_logit(zs, np.where(copies, np.inf, off)).beta
    assert np.abs(kept - beta).max() < np.abs(masked - beta).max()


def test_copies_of_the_positive_are_masked():
    torch.manual_seed(0)
    u = F.normalize(torch.randn(3, 4), dim=-1)
    v = F.normalize(torch.randn(3, 4), dim=-1)
    v[1] = v[0]
    ids = torch.tensor([5, 5, 9])
    s = u @ v.T
    expect = torch.stack(
        [
            torch.logsumexp(s[0, [0, 2]], 0) - s[0, 0],
            torch.logsumexp(s[1, [1, 2]], 0) - s[1, 1],
            torch.logsumexp(s[2], 0) - s[2, 2],
        ]
    ).mean()
    assert torch.allclose(in_batch_loss(u, v, ids, None, 1.0, copies="mask"), expect)


def test_one_column_per_title():
    """Titles 5, 5, 9 and an extra 5 give two columns: the first 5 and the 9."""
    torch.manual_seed(0)
    u, log_q = F.normalize(torch.randn(3, 4), dim=-1), torch.tensor([-1.0, -1.0, -3.0, -1.0])
    v = F.normalize(torch.randn(2, 4), dim=-1)
    ids = torch.tensor([5, 5, 9, 5])
    logits = u @ v.T - torch.tensor([-1.0, -3.0])
    expect = F.cross_entropy(logits, torch.tensor([0, 0, 1]))
    got = in_batch_loss(u, v[[0, 0, 1, 0]], ids, log_q, 1.0, copies="once")
    assert torch.allclose(got, expect)
    with pytest.raises(ValueError, match="copies"):
        in_batch_loss(u, v[[0, 0, 1]], ids[:3], None, 1.0, copies="all")


def test_the_definition_of_q_decides_what_to_do_with_copies():
    """Part 3, Section 4, in full. 50 titles with known appeal, batches of 64 plays.

    With q = share of plays, keep every column. With q = P(the title is in the batch at all), keep
    one column per title. The second q with all columns kept pushes popular titles down.
    """
    rng = np.random.default_rng(0)
    n, batch = 50, 64
    utility = np.sort(rng.normal(0, 1.5, n))[::-1].copy()
    share = np.exp(utility) / np.exp(utility).sum()
    in_batch = 1 - (1 - share) ** batch
    plays = torch.as_tensor(rng.choice(n, (1500, batch), p=share))
    top5 = share[:5].sum()

    def fitted_share_of_top_titles(q, copies) -> float:
        score = torch.zeros(n, 1, dtype=torch.float64, requires_grad=True)
        log_q, member = torch.as_tensor(np.log(q)), torch.ones(batch, 1, dtype=torch.float64)
        opt = torch.optim.Adam([score], lr=0.1)
        for group in plays.split(50):
            loss = sum(in_batch_loss(member, score[b], b, log_q[b], 1.0, copies) for b in group)
            opt.zero_grad()
            (loss / len(group)).backward()
            opt.step()
        return torch.softmax(score[:, 0], 0)[:5].sum().item()

    assert fitted_share_of_top_titles(share, "keep") == pytest.approx(top5, abs=0.06)
    assert fitted_share_of_top_titles(in_batch, "once") == pytest.approx(top5, abs=0.06)
    assert fitted_share_of_top_titles(in_batch, "keep") < top5 - 0.15


def test_promotion_looks_like_appeal_without_the_bonus():
    """Part 3, Section 3. Titles 0 and 1 are equally appealing, and only title 0 is promoted."""
    rng = np.random.default_rng(0)
    n, appeal, bonus = 6000, np.array([-2.0, -2.0, -2.5]), np.log(3)
    recommended = (rng.random((n, 3)) < [0.9, 0.1, 0.1]).astype(float)
    u = np.column_stack([appeal + bonus * recommended, np.zeros(n)])
    chosen = (u + rng.gumbel(size=u.shape)).argmax(1)
    plain = fit_title_appeal(chosen, recommended, bonus=False).beta
    full = fit_title_appeal(chosen, recommended)
    assert plain[0] - plain[1] > 0.6
    assert np.abs(full.beta - [*appeal, bonus]).max() < 4 * full.stderr.max()


def test_log_q_shifts_by_a_constant_do_not_matter():
    torch.manual_seed(0)
    u, v, q = torch.randn(6, 4), torch.randn(6, 4), torch.rand(6).log()
    ids = torch.arange(6)
    a, b = in_batch_loss(u, v, ids, q, 0.5), in_batch_loss(u, v, ids, q + 3, 0.5)
    assert torch.allclose(a, b)


def test_streaming_frequency_converges():
    rng = np.random.default_rng(0)
    p = np.array([0.5, 0.1, 0.02])
    f = StreamingFrequency(3, lr=0.02)
    est = []
    for step in range(20_000):
        batch = np.flatnonzero(rng.random(3) < p)
        if batch.size:
            f.update(batch)
        else:
            f.step += 1
        if step > 5000:
            est.append(1 / f.gap)
    assert np.allclose(np.mean(est, 0), p, rtol=0.15)


def test_feature_sets_decide_the_family(small_split):
    """An ID-only tower cannot tell new titles apart. A content tower can."""
    q = make_queries(small_split.train, np.arange(5), small_split.cutoff, small_split.end)
    cold = small_split.cold_items()
    by_id = TwoTowerRecommender("id", epochs=1).fit(small_split.train).score_queries(q)
    hybrid = TwoTowerRecommender("hybrid", epochs=1).fit(small_split.train).score_queries(q)
    assert np.ptp(by_id[:, cold], axis=1).max() < 1e-5
    assert np.ptp(hybrid[:, cold], axis=1).min() > 1e-3


def test_ivf_is_exact_when_all_clusters_are_searched():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(500, 16))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    index = IVFIndex(8).build(v)
    q = v[3] + 0.1
    assert index.search(q, 10, n_probe=8).tolist() == metrics.top_k(v @ q, 10)[0].tolist()


# ---- funnel and cold start


def test_stage_of_loss():
    t = Trace(np.arange(10), np.arange(6), np.arange(4), np.arange(2))
    stages = [stage_of_loss(t, i) for i in (11, 7, 5, 3, 1)]
    assert stages == list(STAGES)
    assert sum(loss_report([t] * 5, [11, 7, 5, 3, 1]).values()) == pytest.approx(1)


def test_diverse_selection():
    v = np.array([[1, 0], [1, 0.01], [0, 1]], float)
    s = np.array([1.0, 0.99, 0.6])
    assert select_diverse(np.arange(3), s, v, 2, trade_off=1.0).tolist() == [0, 1]
    assert select_diverse(np.arange(3), s, v, 2, trade_off=0.5).tolist() == [0, 2]
    one_series = np.array([7, 7, -1])
    assert select_diverse(np.arange(3), s, v, 3, 1.0, one_series).tolist() == [0, 2]


def test_exploration_beats_greedy():
    appeal, shows = np.array([0.10, 0.13]), np.array([1000, 0])
    plays = np.array([100, 0])
    g, t = (run_bandit(p, appeal, plays, shows, 3000, 200) for p in ("greedy", "thompson"))
    assert t.regret < g.regret


# ---- sequences, codes, scaling


def test_multi_token_weights():
    ts = torch.tensor([[0.0, 12.0, 36.0]])
    w = multi_token_weights(ts, 12.0, horizon=30.0)[0]
    assert torch.allclose(w, torch.tensor([[1.0, 0.5, 0.0], [0.0, 1.0, 0.25], [0.0, 0.0, 1.0]]))
    assert torch.equal(multi_token_weights(ts, None, 30.0)[0], torch.eye(3))


def test_sampled_softmax_approaches_the_full_loss():
    g = torch.Generator().manual_seed(0)
    items, h = torch.randn(300, 8, generator=g) * 0.5, torch.randn(64, 8, generator=g)
    y = torch.randint(300, (64,), generator=g)
    full = F.cross_entropy(h @ items.T, y).item()
    est = np.mean([sampled_softmax_loss(h, y, items, 3000, g).item() for _ in range(30)])
    assert est == pytest.approx(full, rel=0.01)


def test_residual_quantizer():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(4, 6)) * 5
    x = centers[rng.integers(0, 4, 200)] + 0.2 * rng.normal(size=(200, 6))
    rq = ResidualQuantizer(n_levels=3, n_codes=4).fit(x)
    assert all(a > b for a, b in zip(rq.errors, rq.errors[1:]))
    ids = rq.assign(x)
    assert len(np.unique(ids, axis=0)) == len(x)
    assert np.array_equal(rq.encode(x[:7]), ids[:7, :-1])


def test_trie_only_allows_real_prefixes():
    ids = np.array([[0, 1, 0], [0, 1, 1], [2, 0, 0]])
    t = CodeTrie(ids)
    assert t.allowed(()) == {0, 2}
    assert t.allowed((0, 1)) == {0, 1}
    assert t.allowed((1,)) == set()
    assert CodeTrie(ids, eligible=np.array([True, True, False])).allowed(()) == {0}


def test_power_law_recovers_the_ceiling():
    size = np.array([1e6, 4e6, 16e6, 64e6, 256e6])
    y = 0.311 - 0.9 * size**-0.15
    law = fit_power_law(size, y)
    assert law.ceiling == pytest.approx(0.311, abs=1e-4)
    assert law.dof == 2 and law.identified
    lo, hi, share = ceiling_interval(size, y, np.full(5, 1e-4), n_boot=50)
    assert lo < 0.311 < hi and share == 1


def test_no_ceiling_without_a_bend():
    """Quality that grows steadily with the log of size has no ceiling to estimate."""
    size = np.array([1e4, 3e4, 9e4, 27e4])
    law = fit_power_law(size, np.array([0.08, 0.12, 0.16, 0.20]))
    assert not law.identified
    # Draws without a ceiling count as infinity. They must not be dropped.
    lo, hi, share = ceiling_interval(size, np.array([0.08, 0.12, 0.16, 0.195]), np.full(4, 0.01))
    assert 0.025 < share < 0.975 and np.isfinite(lo) and np.isinf(hi)


def test_procrustes_recovers_a_rotation():
    rng = np.random.default_rng(0)
    old = rng.normal(size=(100, 6))
    rot = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    new = old @ rot.T
    r = procrustes_align(new, old)
    assert np.allclose(new @ r, old)
    assert np.allclose(r @ r.T, np.eye(6))


# ---- causal


def test_gap_decomposition_adds_up():
    rng = np.random.default_rng(0)
    y0, lift = rng.random(1000) * 0.1, rng.random(1000) * 0.05
    t = rng.random(1000) < y0 * 5
    g = causal.decompose_gap(y0, y0 + lift, t)
    assert g.total == pytest.approx((y0 + lift)[t].mean() - y0.mean())
    assert sum(g.shares().values()) == pytest.approx(1)


def test_shock_estimator_needs_the_filter():
    runs = [causal.simulate_shocks(seed=s) for s in range(5)]
    truth = np.mean([d.causal_share for d in runs])
    good = np.mean([causal.causal_share_from_shocks(d).causal_share for d in runs])
    loose = [causal.causal_share_from_shocks(d, max_direct_change=None) for d in runs]
    bad = np.mean([e.causal_share for e in loose])
    assert good == pytest.approx(truth, abs=0.05)
    assert bad > truth + 0.2


def test_ab_test_has_the_promised_power():
    n = causal.sample_size_two_proportions(0.10, 0.12)
    rng = np.random.default_rng(0)
    c, t = rng.binomial(n, 0.10, 4000), rng.binomial(n, 0.12, 4000)
    power = np.mean([causal.ab_test(a, n, b, n).p_value < 0.05 for a, b in zip(c, t)])
    assert power == pytest.approx(0.80, abs=0.03)
