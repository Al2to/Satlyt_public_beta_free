"""
Motive Client Script using NatNet
This script demonstrates how to pull data from a Motive Server.
Make sure to install the natnet client library first:
    pip install natnet
"""
from natnet.nat_net_client import NatNetClient
from natnet.data_frame import DataFrame
import time

def receive_new_frame(data_frame: DataFrame):
    """
    Callback function that receives new frame data from Motive.
    """
    print(f"\n--- New Frame Received ---")
    
    if data_frame.rigid_bodies:
        rbs = data_frame.rigid_bodies
        print(f"Rigid Bodies ({len(rbs)}):")
        for rb in rbs:
            print(f"  ID: {rb.id_num}")
            print(f"  Position: {rb.pos}")
            print(f"  Rotation: {rb.rot}")
            
    if data_frame.labeled_markers:
        markers = data_frame.labeled_markers
        print(f"Markers ({len(markers)}):")
        for m in markers:
            print(f"  ID: {m.id_num} | Position: {m.pos}")


def run_client():
    # PC A's IP (Where this script is running)
    client_ip_address = "0.0.0.0"
    
    # Motive PC IP (Server broadcasting the data)
    server_ip_address = "10.44.68.78"

    print(f"Starting NatNet Client...")
    print(f"Local IP    : {client_ip_address}")
    print(f"Server IP   : {server_ip_address}")
    
    try:
        # Initialize NatNetClient
        # Connecting over a VPN/Tailscale usually requires disabling multicast
        # and relying on Unicast.
        client = NatNetClient(
            server_ip_address=server_ip_address,
            local_ip_address=client_ip_address,
            use_multicast=False # <--- Important for Tailscale/VPNs
        )
        
        # Connect to the Motive Server explicitly
        print("Connecting to Motive server...")
        client.connect(timeout=5.0)
        print(f"Connected to Motive! Server Info: {client.server_info}")

        # Set the listener callback for data frames
        client.on_data_frame_received_event.handlers.append(receive_new_frame)
        
        # Run the client asynchronously
        print("\nStarting background listener. Press Ctrl+C to stop.\n")
        client.run_async()
        
        # Keep the main thread alive while the background listener handles frames
        while True:
            time.sleep(1)
            
    except TimeoutError:
        print("Connection timed out! Motive not found.")
        print("Make sure Motive is running, streaming is enabled, and the IPs are correct.")
        print("Motive settings -> Data Streaming Pane -> Local Interface must match the server_ip_address in this script.")
        print("Also ensure Tailscale allows traffic between these two PCs on command port 1510 and data port 1511.")
    except Exception as e:
        print(f"Error starting client: {e}")

if __name__ == "__main__":
    run_client()
