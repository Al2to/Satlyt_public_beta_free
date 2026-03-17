import pygame
import sys
from natnet.nat_net_client import NatNetClient
from natnet.data_frame import DataFrame
import time
import threading
from collections import deque

# Global variables to hold the traces of positions
# Dictionary mapping ID to a deque of (x, y, z, timestamp) tuples
# We use deque to easily keep a rolling window of history
asset_traces = {}
positions_lock = threading.Lock()

# How long to keep the trace (in seconds)
TRACE_DURATION = 5.0

def receive_new_frame(data_frame: DataFrame):
    """
    Callback function that receives new frame data from Motive.
    """
    current_time = time.time()
    
    with positions_lock:
        # If there are assets, process them
        if getattr(data_frame, "assets", None):
            for asset in data_frame.assets:
                # We can track the asset's active rigid bodies or markers
                # For this setup, we'll track the "AssetMarkerData" elements
                if hasattr(asset, "markers") and asset.markers:
                    for marker in asset.markers:
                        asset_id = f"Asset_{asset.asset_id}_Marker_{marker.marker_id}"
                        
                        if asset_id not in asset_traces:
                            asset_traces[asset_id] = deque()
                        
                        # Add new position to history
                        asset_traces[asset_id].append((marker.pos[0], marker.pos[1], marker.pos[2], current_time))
        
        # Also include standard RigidBodies just in case Motive isn't configured for Assets
        if getattr(data_frame, "rigid_bodies", None):
            for rb in data_frame.rigid_bodies:
                rb_id = f"RB_{rb.id_num}"
                if rb_id not in asset_traces:
                    asset_traces[rb_id] = deque()
                    
                asset_traces[rb_id].append((rb.pos[0], rb.pos[1], rb.pos[2], current_time))

        # Clean up old trace data older than TRACE_DURATION
        for p_id in list(asset_traces.keys()):
            while asset_traces[p_id] and (current_time - asset_traces[p_id][0][3]) > TRACE_DURATION:
                asset_traces[p_id].popleft()
                
            # If tracking was lost for 5 seconds entirely, delete the key
            if not asset_traces[p_id]:
                del asset_traces[p_id]


def main():
    # Initialize pygame
    pygame.init()
    
    # Increase display resolution slightly for better trace viewing
    width, height = 1000, 1000
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Motive Live Visualizer (+ Asset Traces)")
    
    # Colors
    BLACK = (20, 20, 25)
    GREEN = (0, 255, 100)
    CYAN = (0, 200, 255)
    WHITE = (240, 240, 240)
    GRID_COLOR = (40, 40, 50)
    AXIS_COLOR = (100, 100, 120)
    
    # Font setup
    font = pygame.font.SysFont(None, 24)

    # Initialize NatNetClient
    client_ip_address = "0.0.0.0"
    server_ip_address = "10.44.68.78"
    
    print("Starting NatNet Client for Visualization...")
    client = NatNetClient(
        server_ip_address=server_ip_address,
        local_ip_address=client_ip_address,
        use_multicast=False
    )
    
    try:
        print("Connecting to Motive server...")
        client.connect(timeout=5.0)
        print(f"Connected to Motive!")
    except Exception as e:
        print(f"Connection failed: {e}")
        pygame.quit()
        sys.exit(1)

    # Set the listener callback for data frames
    client.on_data_frame_received_event.handlers.append(receive_new_frame)
    client.run_async()

    # Scale and offsets
    scale = 180  # Pixels per meter
    offset_x = width // 2
    offset_y = height // 2

    # Polling rate for the display (Motive runs very fast, we just draw what we have at ~120fps)
    # The background thread receives data instantly, we just redraw faster now.
    clock = pygame.time.Clock()
    running = True

    print("\nVisualizer running! Tracking 'Assets' and 'Rigid Bodies' with a 5-second trace tail.")
    
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                
        # Clear the screen
        screen.fill(BLACK)
        
        # Draw grid (every 0.5 meters)
        for i in range(-20, 20):
            # Vertical
            pygame.draw.line(screen, GRID_COLOR, (offset_x + i * (scale/2), 0), (offset_x + i * (scale/2), height), 1)
            # Horizontal  
            pygame.draw.line(screen, GRID_COLOR, (0, offset_y + i * (scale/2)), (width, offset_y + i * (scale/2)), 1)

        # Draw main axes
        pygame.draw.line(screen, AXIS_COLOR, (0, offset_y), (width, offset_y), 2)
        pygame.draw.line(screen, AXIS_COLOR, (offset_x, 0), (offset_x, height), 2)

        # Labels
        screen.blit(font.render("+X (Right)", True, AXIS_COLOR), (width - 100, offset_y + 10))
        screen.blit(font.render("-X (Left)", True, AXIS_COLOR), (10, offset_y + 10))
        screen.blit(font.render("-Z (Forward)", True, AXIS_COLOR), (offset_x + 10, 10))
        screen.blit(font.render("+Z (Backward)", True, AXIS_COLOR), (offset_x + 10, height - 30))

        with positions_lock:
            # Create a shallow copy of the dict keys/lists to prevent threading issues
            traces_copy = {k: list(v) for k, v in asset_traces.items()}

        current_time = time.time()
        
        # Draw Traces and Heads
        for p_id, history in traces_copy.items():
            if not history:
                continue
                
            # 1. Draw the Trace/Tail (Lines connecting history)
            # We fade the line color based on age
            # Choose color based on type (Asset vs RB)
            base_color = CYAN if "Asset" in p_id else GREEN
            
            if len(history) > 1:
                # Build an array of screen points
                screen_points = []
                for idx, (x, y, z, t) in enumerate(history):
                    sx = int(x * scale) + offset_x
                    sy = int(z * scale) + offset_y
                    
                    # Age factor: 0.0 (new) to 1.0 (old)
                    age_seconds = current_time - t
                    age_factor = min(age_seconds / TRACE_DURATION, 1.0)
                    
                    # Optional: Could use Pygame Surface alpha for fading, 
                    # but simple lines works fine. We will draw line segments.
                    if idx > 0:
                        prev_sx = int(history[idx-1][0] * scale) + offset_x
                        prev_sy = int(history[idx-1][2] * scale) + offset_y
                        
                        # Interpolate color towards background black for fade effect
                        r = int(base_color[0] * (1.0 - age_factor))
                        g = int(base_color[1] * (1.0 - age_factor))
                        b = int(base_color[2] * (1.0 - age_factor))
                        
                        pygame.draw.line(screen, (r, g, b), (prev_sx, prev_sy), (sx, sy), 2)

            # 2. Draw the live position (the "Head" of the trace)
            last_x, last_y, last_z, _ = history[-1]
            head_sx = int(last_x * scale) + offset_x
            head_sy = int(last_z * scale) + offset_y
            
            pygame.draw.circle(screen, base_color, (head_sx, head_sy), 8)
            pygame.draw.circle(screen, WHITE, (head_sx, head_sy), 3)
            
            # 3. Draw text labels next to the head
            label_id = font.render(p_id, True, WHITE)
            label_coords = font.render(f"Height: {last_y:.2f}m", True, base_color)
            screen.blit(label_id, (head_sx + 15, head_sy - 20))
            screen.blit(label_coords, (head_sx + 15, head_sy))

        pygame.display.flip()
        
        # Increase the frame rate to 240 FPS for ultra-smooth rendering.
        # (Pass 0 to `clock.tick(0)` if you want an entirely uncapped framerate)
        clock.tick(240)

    client.shutdown()
    pygame.quit()
    print("Visualizer closed.")

if __name__ == "__main__":
    main()
