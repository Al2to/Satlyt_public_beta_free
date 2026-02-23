# node/buffer.py
# Very simple in-memory FIFO buffer with basic persistence stub

import time, json, os

class PacketBuffer:
    def __init__(self, max_size=1000, persist_file=None):
        self.queue = []
        self.max_size = max_size
        self.persist_file = persist_file

    def enqueue(self, pkt):
        if len(self.queue) >= self.max_size:
            # drop oldest
            self.queue.pop(0)
        self.queue.append(pkt)

    def dequeue(self):
        if self.queue:
            return self.queue.pop(0)
        return None

    def pending(self):
        return list(self.queue)

    def save(self):
        if self.persist_file:
            with open(self.persist_file, 'w') as f:
                json.dump(self.queue, f)

    def load(self):
        if self.persist_file and os.path.exists(self.persist_file):
            with open(self.persist_file, 'r') as f:
                self.queue = json.load(f)
    def store(self, pkt):
        self.enqueue(pkt)

    def remove(self, pkt_id):
        """Remove a packet by its ID if present."""
        self.queue = [p for p in self.queue if p.get('id') != pkt_id]

    def retrieve(self):
        return self.dequeue()