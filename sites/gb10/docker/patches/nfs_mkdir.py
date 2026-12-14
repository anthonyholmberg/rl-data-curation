"""Patch verl's local_mkdir_safe so checkpoint folders can be created from several nodes on NFS.

verl creates checkpoints/<exp>/global_step_N/actor from every trainer rank at once. Its lock is a file
in each node's local /tmp, so it doesn't coordinate across nodes. On NFS, when one node creates
global_step_N, another node may still have "doesn't exist" cached for it: its makedirs gets EEXIST for
global_step_N (ignored) and then ENOENT for global_step_N/actor, and the run dies (seen at the first
checkpoint saves on the GB10s). The patched version retries, listing the parent folders in between,
which makes the NFS client fetch them fresh.
Run at image build time: python nfs_mkdir.py /opt/verl/verl/utils/fs.py
"""

import sys
from pathlib import Path

HELPER = '''

def _makedirs_nfs(path):
    """os.makedirs(path, exist_ok=True), retried while another node's new parent folder isn't visible yet."""
    import time

    for attempt in range(20):
        try:
            os.makedirs(path, exist_ok=True)
            return
        except FileNotFoundError:
            parent = os.path.dirname(path)
            while parent and parent != os.path.dirname(parent):
                try:
                    os.listdir(parent)  # refreshes this NFS client's view of the folder
                except OSError:
                    pass
                parent = os.path.dirname(parent)
            time.sleep(0.5 * (attempt + 1))
    os.makedirs(path, exist_ok=True)

'''

path = Path(sys.argv[1])
src = path.read_text()
if "_makedirs_nfs" in src:
    sys.exit(0)
start = src.index("def local_mkdir_safe(")
end = src.index("return path", start)
body = src[start:end]
assert body.count("os.makedirs(path, exist_ok=True)") == 2, "verl's local_mkdir_safe changed; review this patch"
src = src[:start] + HELPER.lstrip("\n") + "\n" + body.replace(
    "os.makedirs(path, exist_ok=True)", "_makedirs_nfs(path)") + src[end:]
path.write_text(src)
print(f"patched {path}")
