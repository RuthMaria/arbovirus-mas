from streamlit.testing.v1 import AppTest

APP = "../src/arbomas/app.py"


def test_app_starts_on_patient_complaint_input() -> None:
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert app.header[0].value == "Relato do paciente"
    assert app.button[0].disabled  # sem relato, não há como iniciar


def test_selecting_example_case_fills_complaint_and_enables_demo_mode() -> None:
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.selectbox(key="case_id").select("dengue_group_d-01").run()
    assert not app.exception
    assert "35 anos" in app.text_area[0].value
    assert not app.checkbox(key="auto_answer").disabled
