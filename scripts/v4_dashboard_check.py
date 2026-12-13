"""Exercise every dashboard task headlessly on validation only."""
from streamlit.testing.v1 import AppTest
from scripts.v4_data import ROOT,OUT,write

if __name__=="__main__":
    app = AppTest.from_file(str(ROOT/"app_v4.py"),default_timeout=90).run()
    assert not app.exception and app.dataframe
    output=[]
    app.radio(key="area").set_value("Experiment").run()
    for name in ("Goal","Study","Tariff"):
        app.radio(key="task").set_value(name).run()
        app.button(key="run").click().run()
        assert not app.exception and len(app.dataframe[0].value)==2
        output.append(dict(task=name,controllers=app.dataframe[0].value.controller.tolist(),passed=True))
        write(OUT/"dashboard.json",output)
    print(output)
