"""gnn-audit: sanity checks for graph datasets and splits.

>>> from gnn_audit import audit
>>> report = audit(data)            # PyG Data object or plain dict
>>> report.show()
>>> report.to_html("graph-audit.html")
"""

from .core import Check
from .report import Report, audit

__version__ = "0.1.2"
__all__ = ["audit", "Report", "Check", "__version__"]
