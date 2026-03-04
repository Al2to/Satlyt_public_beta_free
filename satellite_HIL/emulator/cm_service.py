# channel_manager/cm_service.py
# Simple Channel Manager that listens to CEN ws_truth (or reads OEF)
# and applies 'tc' netem rules on local veth interfaces.
#
# WARNING: uses `tc` commands — needs root on Linux.

import asyncio, json, math, subprocess, os
import aiohttp
from datetime import datetime

C = 299792.458  # km/s

def compute_rtt_ms(distance_km):
    return 2.0 * distance_km / C * 1000.0

def map_distance_to_params(distance_km):
    # Tunable mapping
    if distance_km < 500:
        return {'bw_kbps': 50000, 'loss_pct': 0.0, 'jitter_ms': 1}
    if distance_km < 1500:
        return {'bw_kbps': 10000, 'loss_pct': 0.1, 'jitter_ms': 3}
    return {'bw_kbps': 1000, 'loss_pct': 1.0, 'jitter_ms': 10}

def apply_tc(iface, delay_ms, jitter_ms, loss_pct, bw_kbps):
    # Note: replace with 'add' when first creating qdisc; 'replace' updates it
    # This minimal approach does not implement tbf rate-limiter properly in all cases
    cmd = f"tc qdisc replace dev {iface} root netem delay {delay_ms}ms {jitter_ms}ms loss {loss_pct}%"
    subprocess.run(cmd, shell=True)
    # rate-limit (optional)
    cmd2 = f"tc qdisc replace dev {iface} parent 1: handle 10: tbf rate {bw_kbps}kbit burst 32kbit latency 400ms"
    subprocess.run(cmd2, shell=True)

async def process_oef_entry(entry):
    # entry has 'contacts' list with distance_km
    for c in entry.get('contacts', []):
        a = c['a']; b = c['b']
        iface_a = f"v_{a}_{b}_a"  # user must create mapping to real veth names in your env
        iface_b = f"v_{a}_{b}_b"
        # if link down, set 100% loss
        if not c.get('up', True):
            apply_tc(iface_a, 0, 0, 100.0, 1)
            apply_tc(iface_b, 0, 0, 100.0, 1)
            continue
        rtt = compute_rtt_ms(c['distance_km'])
        params = map_distance_to_params(c['distance_km'])
        # apply half RTT on each direction
        apply_tc(iface_a, rtt/2.0, params['jitter_ms'], params['loss_pct'], params['bw_kbps'])
        apply_tc(iface_b, rtt/2.0, params['jitter_ms'], params['loss_pct'], params['bw_kbps'])

async def cm_loop(oef_ws_url='http://localhost:8000/ws_truth'):
    session = aiohttp.ClientSession()
    # We will use regular polling of CEN truth endpoint for simplicity (fallback)
    async with session.ws_connect(oef_ws_url) as ws:
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT:
                entry = json.loads(msg.data)
                await process_oef_entry(entry)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--cen_ws', default='ws://localhost:8000/ws_truth')
    args = parser.parse_args()
    try:
        asyncio.run(cm_loop(args.cen_ws))
    except KeyboardInterrupt:
        print("CM exiting")

import random

class ChannelManager:
    def __init__(self, loss_prob=0.05, base_latency_ms=200):
        self.loss_prob = loss_prob
        self.base_latency_ms = base_latency_ms

    async def transmit(self, packet):
        """Simulate latency, jitter, and packet loss."""
        if random.random() < self.loss_prob:
            print(f"[CM] Packet {packet['src']}→{packet['dst']} dropped (simulated loss)")
            return 0.0
        # add random latency variation
        delay = (self.base_latency_ms / 1000.0) + random.uniform(0.0, 0.05)
        await asyncio.sleep(delay)
        return delay
        