from streamlit.testing.v1 import AppTest


def test_mission_operations_tab_renders():
    app = AppTest.from_file("tests/fixtures/mission_tab_smoke_app.py")
    app.run(timeout=20)
    assert not app.exception
    assert any("Mission Operations" in h.value for h in app.header)
