# Motive NatNet Tracking Client

This folder contains Python scripts for receiving and visualizing high-speed 3D motion capture coordinate data directly from an OptiTrack Motive Server. 

The scripts utilize the `natnet` Python SDK to unpack spatial DataFrames over local networks or VPN tunnels like Tailscale using UDP Unicast protocols.

## Included Scripts

1. **`motive_client.py`:** A backend data listener. Connects to the Motive stream and parses out the raw positional arrays (`X`, `Y`, `Z`) and rotational quaternions for integration into downstream scripts.
2. **`motive_visualizer.py`:** A `pygame` based graphical user interface. Maps the incoming spatial data instantly to a top-down 2D GUI. Assets and Rigid Bodies are rendered in real-time with dynamically fading 5-second positional trace tracking histories.

---

## 1. Environment Setup

It is heavily recommended to run these files within an isolated Python Virtual Environment to keep the dependencies clean.

1. Create and activate a Virtual Environment inside this folder:
```bash
# MacOS / Linux:
python3 -m venv venv
source venv/bin/activate

# Windows:
python -m venv venv
venv\Scripts\activate
```

2. Install the necessary data extraction (`natnet`) and visualization (`pygame`) dependencies:
```bash
pip install -r requirements.txt
```

---

## 2. Server Setup (Motive Software)

Because VPN tunnels like Tailscale often drop default *Multicast* broadcasting, the OptiTrack **Motive Server** (PC B) must be configured for strict point-to-point **Unicast** broadcasting over its local interface.

1. In Motive, open the **Data Streaming Pane**.
2. Check the box for **Enable**.
3. **Local Interface:** Set this strictly to the physical IP address of PC B (e.g. `10.44.68.78` or `192.x.x.x`). Do *not* bind this to the Tailscale IP.
4. **Transmission Type:** Change this to **Unicast**.
5. **Clients / Destination:** In the Unicast options, add the target Tailscale IP of your Python PC (e.g., PC A - `100.124.249.8`).
6. **Data Options:** Ensure that the data components you want streamed (e.g., *Rigid Bodies*, *Asset Markers*, etc.) are switched to `True`.

### Maximizing Tracking Fluidity:
If the visualizer's tracing line looks choppy or laggy while moving the physical object:
- In the Motive *Devices* tab, increase the hardware **Camera Frame Rate** (to 120Hz or 240Hz). Motive can only stream coordinate packets as fast as the physical cameras capture them!

---

## 3. Running the Scripts

Once your virtual environment is active (`source venv/bin/activate`), start the visualizer by running:

```bash
python motive_visualizer.py
```

Close the visualizer window to stop listening to the UDP stream.
