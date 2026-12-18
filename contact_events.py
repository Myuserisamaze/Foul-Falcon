"""Timing and contact episodes shared by the live referee and replay tests."""

from dataclasses import dataclass, field


def advance_phase(phase, start, now, durations):
    """Carry overshoot through phase boundaries, including after slow frames."""
    phases = tuple(durations)
    while start is not None and phase in durations:
        end = start + durations[phase]
        if now < end:
            return phase, start, end - now
        index = phases.index(phase) + 1
        if index == len(phases):
            return "MATCH_OVER", None, 0.0
        phase, start = phases[index], end
    return phase, start, 0.0


@dataclass
class _Episode:
    hits: int = 0
    misses: int = 0
    reported: set = field(default_factory=set)


class ContactEvents:
    """Track one episode per robot pair, with one alert per eligible offender.

    Feed one complete snapshot per inference. Missing IDs interrupt confirmation
    but cannot prove separation. A gap also interrupts partial release evidence.
    """

    def __init__(self, confirm=3, release=3, max_gap=0.35):
        self.confirm = confirm
        self.release = release
        self.max_gap = max_gap
        self.clear()

    def clear(self):
        self.pairs = {}
        self.last_time = None

    def update(self, now, visible, contacts, uncertain=()):
        """Map ordered ID pairs to eligible offenders. Uncertain pairs use sorted IDs."""
        if self.last_time is not None and now <= self.last_time:
            return []
        gap = self.last_time is not None and now - self.last_time > self.max_gap
        self.last_time = now
        alerts = []
        for pair, episode in list(self.pairs.items()):
            if gap:
                episode.hits = episode.misses = 0
            if pair in contacts:
                continue
            episode.hits = 0
            if not visible.issuperset(pair) or tuple(sorted(pair)) in uncertain:
                episode.misses = 0
            else:
                episode.misses += 1
            if not episode.reported or episode.misses >= self.release:
                del self.pairs[pair]

        for pair, eligible in contacts.items():
            episode = self.pairs.setdefault(pair, _Episode())
            episode.misses = 0
            episode.hits += 1
            if episode.hits >= self.confirm:
                for offender in eligible:
                    if offender not in episode.reported:
                        episode.reported.add(offender)
                        alerts.append((pair, offender))
        return alerts
