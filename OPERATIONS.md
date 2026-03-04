# Operations Guide

## Default UI Entrypoint

Launch the app with:

```bash
streamlit run app.py
```

`app.py` is the stable entrypoint and forwards to the latest UI implementation (`app_improved.py`).

## Recommended Startup (Windows PowerShell)

```powershell
cd sat-routing-streamlit
python -m streamlit run app.py --server.port 8501
```

## If the UI Does Not Open

1. Check whether the port is already in use:

```powershell
Get-NetTCPConnection -LocalPort 8501 -State Listen
```

2. If port `8501` is occupied, either stop the existing process or use another port:

```powershell
python -m streamlit run app.py --server.port 8502
```

3. Verify the local endpoint:

```powershell
Invoke-WebRequest http://localhost:8501 -UseBasicParsing
```

## Stop Existing Streamlit Processes (Windows)

List likely processes:

```powershell
Get-Process | Where-Object { $_.ProcessName -match 'python|streamlit' }
```

Stop a specific PID:

```powershell
Stop-Process -Id <PID>
```

## Mission Operations Tab Workflow

1. Open the `Mission Operations` tab.
2. Start the CEN server.
3. Start selected node agents.
4. Apply mission settings and scenario.
5. Refresh mission data and review telemetry/stats.

## Notes

- Use `app.py` for normal operation.
- `app_improved.py` remains the implementation file for the current UI.
- Old default UI code was removed from `app.py` to avoid launching the outdated interface.
