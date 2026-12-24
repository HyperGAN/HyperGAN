"""Local viewer and mirror port policy, free of serving, socket and numerical imports.

Stable default ports keep bookmarked browser URLs and remote mirror targets
valid across restarts and across runs under the same runs root. At most one
persistent dashboard process runs per runs root on fixed port 8765, and the
detached remote mirror service defaults to fixed port 8766. An occupied port is
an error naming its owner, never a search for another port.
"""

DEFAULT_VIEWER_PORT = 8765
DEFAULT_MIRROR_PORT = 8766
