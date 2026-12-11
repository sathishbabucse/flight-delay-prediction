"""Inject model/model_for_app.json into app_template.html -> app/flight_delay_app.html
Usage: python make_app.py <model_json> <template_html> <out_html>"""
import json, sys
m = json.load(open(sys.argv[1]))
html = open(sys.argv[2]).read().replace("__MODEL__", json.dumps(m).replace("</", "<\\/"))
open(sys.argv[3], "w").write(html)
print("saved", sys.argv[3])
