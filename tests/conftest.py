"""Test bootstrap.

The API persists every commit under ``STATE_DIR`` (default ``/data/sessions``).
Point it at a throw-away directory *before* ``app.config`` is imported, so
tests never touch the real data volume.
"""

import atexit
import os
import shutil
import tempfile

TEST_STATE_DIR = tempfile.mkdtemp(prefix="ctc-test-state-")
os.environ["STATE_DIR"] = TEST_STATE_DIR
atexit.register(shutil.rmtree, TEST_STATE_DIR, True)
