"""External OD9 judge. The model receives only delayed signed utility."""
import numpy as np

from behavior.core import WINDOWS, UTILITY, judge
from .osu_mania_fly_arena import LN_TAIL_WINDOWS, _judge_window


class Feedback:
    def __init__(self, chart, lead_in_ms, mode):
        if mode not in ("compartment_da", "global_da"):
            raise ValueError(mode)
        self.notes = [[n for n in chart.notes if n.key == k] for k in range(4)]
        self.pos = [0]*4
        self.tail = [None]*4
        self.lead = lead_in_ms
        self.mode = mode

    def step(self, t_ms, downs, ups):
        """Consume only already observed switch events. Deliver on the next tick."""
        t = t_ms - self.lead
        pulse = np.zeros(4, np.float32)
        for k, notes in enumerate(self.notes):
            p = self.pos[k]
            end = self.tail[k]
            if end is not None and (ups[k] or t-end > LN_TAIL_WINDOWS[4]):
                result = _judge_window(abs(t-end), LN_TAIL_WINDOWS) if ups[k] else 5
                pulse[k] += UTILITY[result]
                self.tail[k] = None
            while p < len(notes) and t-notes[p].start_ms > WINDOWS[4]:
                pulse[k] += UTILITY[5]
                p += 1
            if downs[k]:
                pulse[k] -= 0.016
                # Use the arena's jack disambiguation on the game side only.
                while p+1 < len(notes) and notes[p+1].start_ms-notes[p].start_ms < 250 and (
                        2*t > notes[p].start_ms + notes[p+1].start_ms):
                    pulse[k] += UTILITY[5]
                    p += 1
                if p < len(notes):
                    note = notes[p]
                    result = judge(t-note.start_ms)
                    if result >= 0:
                        pulse[k] += UTILITY[result]
                        if note.is_ln and result < 5:
                            self.tail[k] = note.end_ms
                        p += 1
            self.pos[k] = p
        if self.mode == "global_da":
            return float(np.clip(pulse.sum(), -1, 1))
        return np.clip(pulse, -1, 1)
