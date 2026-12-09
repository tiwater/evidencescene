"""Server-side entrypoints for EvidenceScene.

Kept out of the package root so that ``import evidencescene`` stays Layer-0 pure: a
controller that only needs the thin client never imports a service host, a geometry
kernel or a perception stack.

    from evidencescene.server import SceneService, SceneHTTPServer
"""

from __future__ import annotations

from evidencescene.service.http_server import SceneHTTPServer
from evidencescene.service.scene_service import SceneService

__all__ = ["SceneHTTPServer", "SceneService"]
