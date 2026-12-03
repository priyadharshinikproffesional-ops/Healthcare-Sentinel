"""
Healthcare Sentinel - Frontend Automated Page Test
Script: tests/test_frontend.py

Executes all 8 pages of the Streamlit Command Center through Streamlit's AppTest
framework, validating that all widgets, charts, and models render with 0 exceptions.
"""

import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_all_pages():
    print("Initializing AppTest from app.py...")
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()

    if at.exception:
        print(f"FAILED on initial load: {at.exception[0].message}")
        sys.exit(1)
    print("Page 1 (Command Center) PASSED OK")

    pages = [
        "1. Command Center",
        "2. Situational Awareness",
        "3. AI Risk Radar",
        "4. Demand Forecast",
        "5. Resource Optimization",
        "6. What-If Simulator",
        "7. AI Action Center",
        "8. Operational Timeline",
    ]

    all_passed = True
    for page_name in pages:
        at.radio[0].set_value(page_name)
        at.run()
        if at.exception:
            print(f"FAILED on {page_name}: {at.exception[0].message}")
            all_passed = False
        else:
            print(f"{page_name}: PASSED OK (0 exceptions)")

    # Test What-If Simulator slider interaction
    print("\nTesting What-If Simulator slider interaction...")
    at.radio[0].set_value("6. What-If Simulator")
    at.run()
    # Find slider for Emergency additional staff and increment it
    if len(at.slider) > 1:
        at.slider[1].set_value(2)
        at.run()
        if at.exception:
            print(f"FAILED on What-If slider interaction: {at.exception[0].message}")
            all_passed = False
        else:
            print("What-If Simulator slider interaction: PASSED OK")

    # Test Department Filter change
    print("\nTesting Department dropdown filter...")
    at.selectbox[0].set_value("emergency")
    at.run()
    if at.exception:
        print(f"FAILED on Department filter: {at.exception[0].message}")
        all_passed = False
    else:
        print("Department Filter: PASSED OK")

    if not all_passed:
        print("\nSome tests failed!")
        sys.exit(1)
    else:
        print("\nALL 8 PAGES AND INTERACTIONS PASSED WITH 0 EXCEPTIONS!")


if __name__ == "__main__":
    test_all_pages()
