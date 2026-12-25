"""The vectorised CartPole used for closed-loop evaluation reproduces Gymnasium's one-step transitions."""
import pytest


def test_cartpole_matches_gymnasium():
    pytest.importorskip("gymnasium")
    from cartpole import check_against_gym
    assert check_against_gym(5) < 1e-6
