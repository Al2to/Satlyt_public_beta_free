# Satlyt HIL Launcher

A unified Hardware-In-The-Loop (HIL) emulation and Machine Learning-driven routing platform for satellite constellations. 

The Satlyt HIL Launcher provides a streamlined UI to control emulation runtimes, generate massive routing datasets, and interactively explore multi-hop routing strategies using Deep Learning and Reinforcement Learning.

## 🚀 How to Run the Application

### 1. Requirements
- Python 3.10+
- Git

### 2. Installation
Clone the repository and initialize submodules (required for the HIL emulator):
```bash
git clone https://github.com/Satlyt/satlyt-hil.git
cd satlyt-hil
git submodule update --init --recursive
```

Create a virtual environment and install dependencies:
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Launch the Application
Start the Streamlit dashboard:
```bash
streamlit run app.py
```
The application will automatically open in your browser at `http://localhost:8501`.

---

## 🧠 Backend Algorithm Architecture

The core routing intelligence is powered by a hybrid architecture combining Graph Neural Networks (GNN) for spatial awareness, Supervised Learning (MLP Ranker) for optimal hop decisions, and Reinforcement Learning (RL) for dynamic network adaptation.

```mermaid
graph TD
    subgraph UI [Frontend Overview]
        App[Satlyt HIL Streamlit App]
    end

    subgraph Emulation [HIL Emulation Runtime]
        CEN[CEN Server - Ground Control]
        Nodes[Satellite Nodes]
        CEN <--> Nodes
    end

    subgraph Algorithm [ML Routing Engine Backend]
        FE[Feature Engineering & Data Loader]
        GNN[GNN Spatial Context Encoder]
        MLP[Learned MLP Ranker]
        RL[RL Adaptive Agent]
        Router[Multi-Hop Routing Logic]
        
        FE -->|Graph Topologies| GNN
        GNN -->|Spatial Embeddings| MLP
        GNN -->|State Embeddings| RL
        MLP -->|Hop Predictions| Router
        RL -->|Dynamic Strategies| Router
    end

    App <-->|Mission Control API| CEN
    App <-->|Dataset Generation & Evaluation| Algorithm
    Nodes -->|Live Telemetry| FE
```

### How It Works

1. **Emulation Runtime**: The HIL emulator runs independent satellite node processes and a central (CEN) server. Real-time telemetry regarding CPU load, queue sizes, and orbital positions is continuously generated.
2. **Feature Engineering**: Raw network topologies and health telemetry are transformed into normalized feature vectors. This captures distances, hardware stress, and signal delays.
3. **GNN Spatial Encoder**: A Graph Neural Network processes the constellation topology to generate rich spatial embeddings, allowing the system to understand the neighborhood context and connectivity of each satellite.
4. **Decision & Routing**: 
   - The **Learned MLP Ranker** uses these embeddings to rapidly score immediate neighbors based on historical success and resource availability.
   - The **RL Agent** explores long-term pathing strategies to dynamically route around network congestion.
   - The **Routing Engine** integrates these ML predictions with fallback heuristics (like Dijkstra-based graph search) to guarantee continuous packet delivery even in unstable conditions.
