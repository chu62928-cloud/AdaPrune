import pytest
from scripts.phase4_reconcile import overlap

def test_cancellation_at_length_boundary():
    t = dict(summary=dict(n=2, client_cancels=1, stop=1, length=1, tokens=3075,
                          positions=3074, limit=3072),
             log=[dict(finish='stop'), dict(finish='client_cancel', discard='vote',
                                            cancel_at=3071, entropy=[0]*3071)])
    assert overlap(t) == (0,1)
    t['summary']['tokens'] -= 1
    with pytest.raises(AssertionError):
        overlap(t)
