"""header module.

The header module defines metadata for header.
The header metadata are useful to keep track of pyCERR
version used in creation of plan container object as well as
date stamp when it is saved.

"""

from dataclasses import dataclass, field
from datetime import datetime, date
from cerr._version import version as cerrVersion

@dataclass
class Header:
    """Metadata of a ``planC``: ``planC.header``.

    Attributes:
        dateCreated (str): Creation date, ``YYYYMMDD``.
        dateLastSaved (str): Date the planC was last saved.
        writer (str): Who or what wrote the planC.
        version (str): pyCERR version that created it.
    """
    dt = datetime.now()
    dateCreated: str = dt.strftime("%Y%m%d")
    dateLastSaved: str = ""
    writer: str = ""
    version: str = cerrVersion

