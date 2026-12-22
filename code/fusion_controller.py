"""Availability-aware Mamdani fusion controller (revision of DroneFusionController).
Inputs: video_prob, audio_prob in [0,1], or None when the channel is UNAVAILABLE
(no frame / camera fault / audio buffer error, reported by the telemetry agent).
Modes: both channels -> original rule base (identical output to the evaluated controller at
X_prev = 0) + coverage rules active only for X_prev Medium/High; one channel -> single-channel
rule base that needs persistence over consecutive cycles to exceed lambda; none -> safe state.
"""
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

U = np.arange(0, 1.01, 0.01)

def _conf(name):
    v = ctrl.Antecedent(U, name)
    v['None'] = fuzz.trimf(U, [0, 0, 0.15]); v['Low'] = fuzz.trimf(U, [0.1, 0.25, 0.45])
    v['Medium'] = fuzz.trimf(U, [0.4, 0.6, 0.8]); v['High'] = fuzz.trapmf(U, [0.75, 0.9, 1, 1])
    return v

def _state(name, cls):
    v = cls(U, name)
    v['Low'] = fuzz.trimf(U, [0, 0, 0.5]); v['Medium'] = fuzz.trimf(U, [0, 0.5, 1]); v['High'] = fuzz.trimf(U, [0.5, 1, 1])
    return v

def _both_rules(V, A, P, Y):
    R = ctrl.Rule
    return [
        R((V['High'] | V['Medium']) & (A['High'] | A['Medium']), Y['High']),
        R((V['High'] | V['Medium']) & (A['Low'] | A['None']) & P['High'], Y['High']),
        R((V['Low'] | V['None']) & (A['High'] | A['Medium']) & P['High'], Y['High']),
        R(V['High'] & A['Low'] & P['Medium'], Y['High']),
        R(V['Low'] & A['High'] & P['Medium'], Y['High']),
        R((V['High'] | V['Medium']) & A['Low'] & P['Low'], Y['Medium']),
        R(V['Low'] & (A['High'] | A['Medium']) & P['Low'], Y['Medium']),
        R(((V['High'] & A['None']) | (V['None'] & A['High'])) & P['Medium'], Y['Medium']),
        R(((V['Medium'] & A['Low']) | (V['Low'] & A['Medium'])) & (P['Low'] | P['Medium']), Y['Medium']),
        R(V['Low'] & A['Low'] & (P['High'] | P['Medium']), Y['Medium']),
        R(((V['Low'] & A['None']) | (V['None'] & A['Low'])) & P['High'], Y['Medium']),
        R(((V['High'] & A['None']) | (V['None'] & A['High'])) & P['Low'], Y['Low']),
        # 'threat fading' (fixed: the original antecedent referenced the output variable)
        R(((V['Medium'] & A['None']) | (V['None'] & A['Medium'])) & (P['Low'] | P['Medium']), Y['Low']),
        R((V['Low'] | V['None']) & (A['Low'] | A['None']) & P['Low'], Y['Low']),
        R(((V['Low'] & A['None']) | (V['None'] & A['Low'])) & P['Medium'], Y['Low']),
        # coverage rules (fire only when X_prev is Medium/High -> no effect at X_prev = 0)
        R(V['None'] & A['None'] & (P['Medium'] | P['High']), Y['Low']),
        R(((V['Medium'] & A['None']) | (V['None'] & A['Medium'])) & P['High'], Y['Medium']),
        R(V['None'] & A['Low'] & P['Medium'], Y['Low']),
        R(V['Low'] & A['None'] & P['Medium'], Y['Low']),
    ]

def _single_rules(X, P, Y):
    R = ctrl.Rule
    return [
        R(X['High'] & (P['High'] | P['Medium']), Y['High']),
        R(X['High'] & P['Low'], Y['Medium']),            # first single-channel contact -> warning only
        R(X['Medium'] & P['High'], Y['High']),
        R(X['Medium'] & (P['Medium'] | P['Low']), Y['Medium']),
        R(X['Low'] & P['High'], Y['Medium']),            # decay
        R(X['Low'] & (P['Medium'] | P['Low']), Y['Low']),
        R(X['None'] & P['High'], Y['Medium']),
        R(X['None'] & (P['Medium'] | P['Low']), Y['Low']),
    ]

class AvailabilityAwareFusion:
    def __init__(self, threshold=0.5, margin=0.01):
        # an alarm requires y_crisp > threshold + margin: the Medium plateau (y_crisp = 0.5 up to
        # floating-point rounding) is a WARNING level and never raises an alarm through rounding noise
        self.threshold = threshold; self.margin = margin; self.prev = 0.0; self.mode = 'both'
        V, A, X = _conf('video_conf'), _conf('audio_conf'), _conf('x_conf')
        P, Y = _state('prev_action', ctrl.Antecedent), _state('alarm_level', ctrl.Consequent)
        self._both = ctrl.ControlSystemSimulation(ctrl.ControlSystem(_both_rules(V, A, P, Y)))
        P1, Y1 = _state('prev_action', ctrl.Antecedent), _state('alarm_level', ctrl.Consequent)
        self._single = ctrl.ControlSystemSimulation(ctrl.ControlSystem(_single_rules(X, P1, Y1)))

    def threat(self, video_prob, audio_prob):
        """Returns y_crisp and updates the state. None = channel unavailable."""
        if video_prob is not None and audio_prob is not None:
            s = self._both; s.input['video_conf'] = float(video_prob); s.input['audio_conf'] = float(audio_prob); self.mode = 'both'
        elif video_prob is not None or audio_prob is not None:
            s = self._single; s.input['x_conf'] = float(video_prob if video_prob is not None else audio_prob)
            self.mode = 'video_only' if video_prob is not None else 'audio_only'
        else:
            self.mode = 'none'; self.prev = 0.0; return 0.0       # safe state; sensor fault reported by telemetry
        s.input['prev_action'] = self.prev
        s.compute(); y = float(s.output['alarm_level']); self.prev = y
        return y

    def is_drone_present(self, video_prob, audio_prob):
        return self.threat(video_prob, audio_prob) > self.threshold + self.margin

    def level(self, y):
        """'alarm' | 'warning' | 'none' for a crisp threat value."""
        if y > self.threshold + self.margin: return 'alarm'
        return 'warning' if y >= self.threshold - self.margin else 'none'

    def reset(self):
        self.prev = 0.0
