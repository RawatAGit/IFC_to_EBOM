"""MEP E-BOM app. Run with `streamlit run app/Home.py` from the repository folder.

The default is the tester's interface: sign in, Projects (upload a model, start, status), E-BOM, Company settings,
Feedback. MEP_FULL_APP=1 opens on New project & run, with E-BOM & Results, the Workspace, Company settings and
Feedback. MEP_DEV_PAGES=1 adds the tester pages to it (common.nav_pages).
"""

from __future__ import annotations

import streamlit as st

import common as c

menu = {section: [st.Page(f, title=t, default=(i == 0 and j == 0)) for j, (f, t) in enumerate(pages)]
        for i, (section, pages) in enumerate(c.nav_pages().items())}
st.navigation(menu[""] if list(menu) == [""] else menu).run()
