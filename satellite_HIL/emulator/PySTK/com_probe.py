import win32com.client

candidates = [
    "STK13.Application",
    "STK13.Application.1",
    "AgUiApplication.AgUiApplication",
    "STK13.Application",
    "STK13.Application.1",
]

for progid in candidates:
    try:
        app = win32com.client.Dispatch(progid)
        print("OK:", progid, "->", type(app))
        break
    except Exception as e:
        print("FAIL:", progid, "->", e)
