# Writes build_info.py (commit and date of this build) so the helper can show its build date and
# tell whether a newer release exists. Run by the build scripts just before PyInstaller.
import datetime
import os
import subprocess
from pathlib import Path

commit = os.environ.get("GITHUB_SHA") or subprocess.run(
    ["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
Path(__file__).with_name("build_info.py").write_text(f'BUILD_COMMIT = "{commit}"\nBUILD_DATE = "{date}"\n')
print(f"build_info.py: commit {commit[:12]}, built {date}")
