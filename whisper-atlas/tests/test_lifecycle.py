import pytest
from atlas.lifecycle import RuntimeState


def test_initialization():
    state = RuntimeState()
    state.initialize()
    assert state.state == 'INITIALIZING'


def test_ready_transition():
    state = RuntimeState()
    state.initialize()
    state.ready()
    assert state.state == 'READY'


def test_stopping_transition():
    state = RuntimeState()
    state.initialize()
    state.ready()
    state.stopping()
    assert state.state == 'STOPPING'


def test_stopped_transition():
    state = RuntimeState()
    state.initialize()
    state.ready()
    state.stopping()
    state.stopped()
    assert state.state == 'STOPPED'


def test_failed_transition():
    state = RuntimeState()
    state.initialize()
    state.ready()
    state.stopping()
    state.failed()
    assert state.state == 'FAILED'
