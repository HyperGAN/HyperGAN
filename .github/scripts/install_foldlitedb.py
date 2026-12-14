"""Install Foldlite DB from an explicit source/wheel or the configured index.

To test an unpublished revision, set repository variable FOLDLITEDB_SOURCE
to an accessible wheel URL or a pip source pinned to an exact revision.
Local developers can point the same variable at their Foldlite checkout.
"""
import os
import subprocess
import sys

source = os.environ.get('FOLDLITEDB_SOURCE', '').strip()
requirement = source or 'foldlitedb>=0.6.0,<0.7'
try:
    subprocess.run([sys.executable, '-m', 'pip', 'install', requirement], check=True)
except subprocess.CalledProcessError:
    raise SystemExit(
        'Foldlite DB is required. Check the package index or set FOLDLITEDB_SOURCE '
        'to an accessible wheel URL, a pinned pip source or a local checkout.'
    )
