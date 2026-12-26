# WellAI Best-Datasets Patch

Copy/extract this ZIP into the root of your existing `wellai_project` and replace matching files.

After replacement:

1. Update dependencies:
   `pip install -r requirements.txt`
2. Restart FastAPI and Streamlit.
3. Open **Student & Teacher Mental Health -> Dataset evidence**.
4. Click **Download best public research datasets** once while connected to the internet.

This patch registers seven dataset sources:

Student:
- Existing 7,022-record supplied student mental-health survey (bundled)
- USSQ validation dataset (downloaded from Zenodo)
- AIOAS 860-student AI occupational-anxiety dataset (downloaded from Zenodo)

Teacher:
- Existing 1,341-teacher well-being/STR dataset (bundled)
- Teacher AI literacy + AI anxiety dataset (downloaded from Zenodo)
- India teacher AI-TPACK/readiness dataset, N=208 (downloaded from Zenodo)
- OECD TALIS 2024 (large official external dataset; catalogued/linked, not auto-downloaded)

The new datasets are used as **evidence sources**, not blindly merged into one ML model. They measure different constructs and populations.
