"""Same-frame processing with a one-deep mailbox for optional live capture overlap."""

from collections import deque
from threading import Condition


class WindowRate:
    def __init__(self, seconds=2.):
        self.seconds = seconds
        self.stamps = deque()

    def add(self, now):
        self.stamps.append(now)
        while now-self.stamps[0] >= self.seconds:
            self.stamps.popleft()
        elapsed = now-self.stamps[0]
        return (len(self.stamps)-1)/elapsed if elapsed > 0 else None


class LatestSlot:
    def __init__(self):
        self.condition = Condition()
        self.pending = None
        self.closed = False
        self.overwritten = 0

    def put(self, item):
        with self.condition:
            if self.closed:
                return None
            if self.pending is not None:
                self.overwritten += 1
            self.pending = item
            self.condition.notify()
            return self.overwritten

    def take(self):
        with self.condition:
            self.condition.wait_for(lambda: self.pending is not None or self.closed)
            item, self.pending = self.pending, None
            return item

    def close(self):
        with self.condition:
            self.closed = True
            self.pending = None
            self.condition.notify_all()
