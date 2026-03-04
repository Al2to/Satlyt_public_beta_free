from ansys.stk.core.stkengine import STKEngine


stk = STKEngine.start_application(no_graphics=True)
print(f"STK version is {stk.version}")