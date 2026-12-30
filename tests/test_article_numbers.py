"""Every number that the six articles compute, with its part and section.

If one of these tests fails, either the code or the article is wrong. Do not relax a test
without checking the article.
"""

import numpy as np
import pytest
import torch

from evorec import toy
from evorec.ann import index_bytes
from evorec.causal import incremental_clicks, sample_size_two_proportions
from evorec.cf import pearson, user_based_scores
from evorec.choice import logit_probabilities
from evorec.cold_start import blended_lift
from evorec.funnel import scoring_seconds
from evorec.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from evorec.mf import restarts
from evorec.semantic_id import shared_prefix
from evorec.serving import decay_weight
from evorec.sid_llm import SIDIndex, compress_history, one_dcg, resolve_joint
from evorec.tokenization import RawEvent, tokenize

R, TOBY = toy.RATINGS, toy.TOBY
LADY, LUCK, LISTENER = (
    toy.FILMS.index(f) for f in ("Lady in the Water", "Just My Luck", "The Night Listener")
)


# ---- Part 1


def test_p1_s4_scoring_time():
    assert scoring_seconds(1_000_000, 0.1) == pytest.approx(100)
    assert scoring_seconds(500, 0.1) == pytest.approx(0.050)


def test_p1_s4_every_stage_removes_titles():
    """Figure 3: 1,000,000 titles, about 900,000 eligible, 5,000, 500, and 20 shown."""
    volumes = list(toy.FUNNEL.values())
    assert volumes == [1_000_000, 900_000, 5_000, 500, 20]
    assert all(a > b for a, b in zip(volumes, volumes[1:])), "a stage that removes nothing"


# ---- Part 2


def test_p2_s2_matrix_density():
    assert np.isfinite(R).sum() == 26 and R.size == 36
    assert np.isnan(R).mean() == pytest.approx(0.28, abs=0.005)
    assert 100e6 / (500_000 * 17_000) == pytest.approx(0.012, abs=0.0005)  # Netflix Prize


@pytest.mark.parametrize(
    ("name", "value", "support"),
    [("Michael", 0.991, 3), ("July", 0.893, 3), ("Peter", 1.0, 2), ("Stephen", -1.0, 2)],
)
def test_p2_s4_similarity(name, value, support):
    s = pearson(R[TOBY], R[toy.MEMBERS.index(name)])
    assert s.value == pytest.approx(value, abs=0.0005)
    assert s.support == support


def test_p2_s4_jay_is_undefined():
    s = pearson(R[TOBY], R[toy.MEMBERS.index("Jay")])
    assert np.isnan(s.value) and s.support == 2


def test_p2_s4_neighbor_scores():
    plain, kept = user_based_scores(R, TOBY)
    assert {toy.MEMBERS[v] for v in kept} == {"Michael", "July"}
    assert plain[[LISTENER, LUCK, LADY]].round(2).tolist() == [3.71, 3.00, 2.50]
    centered, _ = user_based_scores(R, TOBY, mean_center=True)
    assert centered[[LISTENER, LUCK, LADY]].round(2).tolist() == [3.64, 2.93, 2.67]
    assert centered[LUCK] - centered[LADY] == pytest.approx(0.26, abs=0.005)


def test_p2_s6_matrix_factorization():
    fits = restarts(R, range(200))
    best, worst = fits[0], fits[-1]
    assert sum(m.loss < best.loss + 1e-3 for m in fits) == 131
    assert sum(m.loss > worst.loss - 1e-3 for m in fits) == 69
    assert worst.loss / best.loss - 1 == pytest.approx(0.09, abs=0.005)
    p = best.predict()[TOBY]
    assert p[LISTENER] == pytest.approx(3.72, abs=0.005)
    assert best.mu == pytest.approx(3.27, abs=0.005)
    assert best.p[TOBY] @ best.q[LISTENER] == pytest.approx(0.60, abs=0.005)
    assert abs(best.user_bias[TOBY] + best.item_bias[LISTENER]) < 0.15  # "nearly cancel"
    w = worst.predict()[TOBY]
    assert max((LADY, LUCK, LISTENER), key=lambda i: w[i]) == LUCK


# ---- Part 3


def test_p2_s6_factorization_machine_scores_an_unseen_pair():
    """True 36 minutes; the regression with pair dummies says 30, the factorization machine 35."""
    from evorec.fm import fit_fm, fit_pair_dummies

    truth, x, y = toy.fm_pair_example()
    assert truth[1, 1] == pytest.approx(36.3, abs=0.05)
    assert fit_pair_dummies(x, y, 7)([[1, 4]])[0] == pytest.approx(29.6, abs=0.05)
    fm = fit_fm(torch.tensor(x), torch.tensor(y - y.mean(), dtype=torch.float32), 7, 1, 600)
    with torch.no_grad():
        assert float(fm(torch.tensor([[1, 4]]))[0]) + y.mean() == pytest.approx(34.8, abs=0.3)


def test_p3_s2_index_size():
    assert index_bytes(1_000_000, 128) == 512_000_000


def test_p3_s4_log_q_example():
    assert 1 / 0.02 == pytest.approx(50)
    assert 1 / 0.0005 == pytest.approx(2000)
    assert np.log(0.02 / 0.0005) == pytest.approx(3.7, abs=0.05)


def test_p3_s4_temperature():
    sharp, soft = (logit_probabilities([0.8, 0.5, 0.1], t) for t in (0.1, 0.5))
    assert (100 * sharp).round(1).tolist() == [95.2, 4.7, 0.1]
    assert (100 * soft).round(1).tolist() == [55.7, 30.6, 13.7]


def test_p3_s6_cold_segment_is_hidden_by_the_average():
    assert blended_lift([0.05, 0.95], [-0.10, 0.01]) == pytest.approx(0.0045)


# ---- Part 4


def test_p4_s3_seven_events_three_tokens():
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    events = [
        RawEvent(days.index(d) * 24 + h, title, action, value)
        for d, h, title, action, value in toy.TOBY_WEEK
    ]
    assert len(events) == 7
    a, b, d = tokenize(events, toy.TOBY_RUNTIME)
    assert (a.title, a.outcome.minutes, a.outcome.sessions) == ("Mystery A", 93, 2)
    assert a.outcome.trailer_seen and a.outcome.finished
    assert (b.title, b.outcome.minutes, b.outcome.thumbs_up) == ("Docu B", 48, True)
    assert (d.title, d.outcome.minutes, d.outcome.finished) == ("Mystery D", 30, False)


def test_p4_s5_semantic_ids():
    ids = toy.SEMANTIC_IDS
    assert shared_prefix(ids["Mystery A"], ids["Mystery D"]) == 2
    assert shared_prefix(ids["Mystery A"], ids["Docu B"]) == 0


def test_p4_s6_decay_weights():
    assert decay_weight([2, 10, 30], 12).round(2).tolist() == [0.89, 0.56, 0.18]
    assert decay_weight(10, 2) < 0.05  # "almost no influence" beyond the first evening


# ---- Part 5


def test_p5_s4_precision_and_recall():
    liked, shown = range(20), [0, 1, 2, 3, 4, 5, 90, 91, 92, 93]
    assert precision_at_k(shown, liked, 10) == pytest.approx(0.60)
    assert recall_at_k(shown, liked, 10) == pytest.approx(0.30)


def test_p5_s4_same_precision_different_ndcg():
    a, b, hits = [1, 2, 7, 8, 9], [7, 8, 9, 1, 2], [1, 2]
    assert precision_at_k(a, hits, 5) == precision_at_k(b, hits, 5) == pytest.approx(0.40)
    assert ndcg_at_k(a, hits, 5) == pytest.approx(1.0)
    assert ndcg_at_k(b, hits, 5) == pytest.approx(0.50, abs=0.005)
    assert reciprocal_rank(a, hits) == 1.0
    assert reciprocal_rank(b, hits) == 0.25


def test_p5_s5_sample_size():
    assert sample_size_two_proportions(0.040, 0.042) == pytest.approx(154_000, rel=0.005)


def test_p5_s5_incremental_clicks():
    assert incremental_clicks(1000, 0.25) == (250, 750)


# ---- Part 6


def test_p6_s3_joint_probability_resolution():
    """ID (12, 47, 8) at 0.30 covers boots with shares 60/30/10%; ID (12, 63, 5) at 0.10 one."""
    codes = np.array([[12, 47, 8], [12, 47, 8], [12, 47, 8], [12, 63, 5]])
    index = SIDIndex(codes, np.ones((4, 1), bool))
    popularity = np.array([6, 3, 1, 5])
    sids, log_p = codes[[0, 3]], np.log([0.30, 0.10])
    assert resolve_joint(sids, log_p, index, 0, popularity, 4).tolist() == [0, 3, 1, 2]
    joint = np.exp(log_p[0]) * popularity[:3] / 10
    assert joint.round(2).tolist() == [0.18, 0.09, 0.03]


def test_p6_s4_history_compression():
    """Socks clicked 40 days ago go; a cart from 60 days and a purchase from 120 days stay."""
    age = [40, 60, 120, 10]
    action = [0, 1, 2, 0]  # socks click, jacket cart, backpack purchase, recent click
    assert compress_history(age, action).tolist() == [False, True, True, True]


def test_p6_s2_one_dcg_gain():
    """A perfectly relevant product with every quality signal at zero gains 46.7 of 100."""
    assert one_dcg([3], [0.0], k=1) == pytest.approx(0.467, abs=0.0005)
    assert one_dcg([3] * 10, [1.0] * 10) == pytest.approx(1.0)


def test_article_two_tower_snippet_matches_the_library():
    """The snippet in Part 3 Section 4, line by line, equals in_batch_loss without duplicates."""
    import torch.nn.functional as F

    from evorec.two_tower import in_batch_loss

    torch.manual_seed(0)
    user, item = F.normalize(torch.randn(16, 8), dim=-1), F.normalize(torch.randn(16, 8), dim=-1)
    log_q, temperature = torch.rand(16).log(), 0.1
    logits = user @ item.T / temperature
    logits = logits - log_q
    labels = torch.arange(len(user))
    article = F.cross_entropy(logits, labels)
    ours = in_batch_loss(user, item, torch.arange(16), log_q, temperature)
    assert torch.allclose(article, ours)
