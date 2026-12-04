"""Fully automatic two-camera single-line referee.

The package layers automation on top of the existing, validated bounce
pipeline.  It never replaces the ball detector, the bounce detector or the
decision thresholds; it discovers cameras, measures software sync, selects the
single target line, builds one calibration per camera and turns fused
ground-contact points into IN / OUT / ON LINE rulings.
"""

from .state import AppState, StateMachine, Transition

__all__ = ["AppState", "StateMachine", "Transition"]
