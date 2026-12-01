import sys
import os
sys.path.insert(0, r"C:\Users\rthan\OneDrive\Desktop\applied")

from streamlit.testing.v1 import AppTest

at = AppTest.from_file(r"C:\Users\rthan\OneDrive\Desktop\applied\app.py", default_timeout=30)
at.run()
assert not at.exception, f"Home Dashboard exception: {at.exception}"
print("Home Dashboard OK. Buttons:", len(at.button), "Images:", len(at.get("image")))

# Navigate to App 1 via button "Start Analysis (App 1)"
for b in at.button:
    if "Start Analysis" in b.label:
        b.click()
        break
at.run()
assert not at.exception, f"App 1 initial exception: {at.exception}"
# Switch to Built-in Sample Gallery in App 1
for r in at.radio:
    if r.key == "app1_source_mode":
        r.set_value("Built-in Sample Gallery")
        break
at.run()
assert not at.exception, f"App 1 gallery exception: {at.exception}"
for b in at.button:
    if b.key == "app1_run":
        b.click()
        break
at.run()
assert not at.exception, f"App 1 run exception: {at.exception}"
print("App 1 OK. Metrics:", [(m.label, m.value) for m in at.metric])

# Navigate to App 2 via sidebar radio
at.sidebar.radio[0].set_value("Texture Pattern Analysis")
at.run()
assert not at.exception, f"App 2 initial exception: {at.exception}"
for r in at.radio:
    if r.key == "app2_source_mode":
        r.set_value("Built-in Sample Gallery")
        break
at.run()
for b in at.button:
    if b.key == "app2_run":
        b.click()
        break
at.run()
assert not at.exception, f"App 2 run exception: {at.exception}"
print("App 2 OK. Metrics:", [(m.label, m.value) for m in at.metric])

# Navigate to App 3 via sidebar radio
at.sidebar.radio[0].set_value("Image Enhancement")
at.run()
assert not at.exception, f"App 3 initial exception: {at.exception}"
for r in at.radio:
    if r.key == "app3_source_mode":
        r.set_value("Built-in Sample Gallery")
        break
at.run()
for b in at.button:
    if b.key == "app3_run":
        b.click()
        break
at.run()
assert not at.exception, f"App 3 run exception: {at.exception}"
print("App 3 OK. Metrics:", [(m.label, m.value) for m in at.metric])

# Navigate to Mathematical Theory
at.sidebar.radio[0].set_value("Mathematical Theory")
at.run()
assert not at.exception, f"Theory exception: {at.exception}"
print("Mathematical Theory OK. Metrics:", [(m.label, m.value) for m in at.metric])

# Navigate to How It Works
at.sidebar.radio[0].set_value("How It Works")
at.run()
assert not at.exception, f"How It Works exception: {at.exception}"
print("How It Works OK.")

# Navigate to About Project
at.sidebar.radio[0].set_value("About Project")
at.run()
assert not at.exception, f"About Project exception: {at.exception}"
print("About Project OK. Dataframes:", len(at.dataframe))
