#!/bin/bash
# DRAFT: as specified by the organizer guide (port 9777, password/token zac2026).
cd /code
/opt/venv-agent/bin/jupyter lab --port 9777 --ip 0.0.0.0 --NotebookApp.password='zac2026' --NotebookApp.token='zac2026' --allow-root --no-browser
