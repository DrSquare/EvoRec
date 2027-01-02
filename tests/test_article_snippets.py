"""The code blocks printed in the articles, run as they are and compared with the library.

Part 2, Section 5: item-to-item filtering. Part 3, Section 4: the two-tower loss. Part 3, Section 5:
LGBMRanker. Between the "article" comments, the lines are copied from the article.
"""

import numpy as np
import torch

from evorec.cf import ItemKNN
from evorec.ranking import FEATURES, build_rows, fit_ranker, predict
from evorec.two_tower import in_batch_loss


def test_p2_s5_item_to_item():
    from scipy.sparse import csr_matrix
    from sklearn.metrics.pairwise import cosine_similarity

    rng = np.random.default_rng(0)
    n_users, n_items, u, K = 40, 12, 3, 5
    user_idx, item_idx = np.nonzero(rng.random((n_users, n_items)) < 0.3)
    event_weight = np.ones(len(user_idx))
    # article
    R = csr_matrix((event_weight, (user_idx, item_idx)), shape=(n_users, n_items))

    S = cosine_similarity(R.T, dense_output=False).tolil()
    S.setdiag(0)
    S = S.tocsr()

    seen = R.getrow(u).indices
    scores = (R.getrow(u) @ S).toarray().ravel()  # sum, not average
    scores[seen] = -np.inf
    top_items = np.argsort(-scores)[:K]
    # article
    ours = ItemKNN(n_neighbors=n_items, shrinkage=0).fit_matrix(R).score_history(R[u])[0]
    ours[seen] = -np.inf
    assert np.allclose(ours, scores)
    assert not set(top_items) & set(seen)


def test_p3_s4_two_tower_loss():
    import torch.nn.functional as F

    torch.manual_seed(0)
    user_features, item_features = torch.randn(16, 8), torch.randn(16, 8)
    user_tower = item_tower = torch.nn.Identity()
    temperature, log_q = 0.1, torch.rand(16).log()
    # article
    user = F.normalize(user_tower(user_features), dim=-1)
    item = F.normalize(item_tower(item_features), dim=-1)

    logits = user @ item.T / temperature  # batch x batch
    logits = logits - log_q  # log_q = log(share of all plays)
    labels = torch.arange(len(user), device=user.device)
    loss = F.cross_entropy(logits, labels)
    # article
    title = torch.arange(16) % 10  # some titles fill two columns, and the loss keeps them
    assert torch.allclose(in_batch_loss(user, item, title, log_q, temperature), loss)


def test_p3_s5_lgbm_ranker(small_log):
    from lightgbm import LGBMRanker

    r = small_log.requests
    similarity = np.zeros((len(small_log.users), len(small_log.items)))
    rows = build_rows(small_log, r[r["ts"] < 28 * 24], similarity)
    X_train, y_train, train_group_sizes = rows.x, rows.y, rows.group
    X_candidates = build_rows(small_log, r[r["ts"] >= 28 * 24], similarity).x
    # article
    ranker = LGBMRanker(
        objective="lambdarank", n_estimators=300, learning_rate=0.05, random_state=42
    )
    ranker.fit(X_train, y_train, group=train_group_sizes)
    scores = ranker.predict(X_candidates)  # sort within each request
    # article
    assert set(np.unique(y_train)) == {0, 1, 2} and (train_group_sizes == 20).all()
    ours = fit_ranker(rows, min_child_samples=20)  # the article keeps LightGBM's default
    assert np.allclose(predict(ours, X_candidates[FEATURES]), scores)
