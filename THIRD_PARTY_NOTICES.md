# Third-party notices

The browser editor bundles these libraries (built into `editor/dist`):

- **three.js**: MIT licence. Copyright (c) three.js authors. https://threejs.org
- **OpenLayers (ol)**: BSD 2-Clause licence. Copyright (c) OpenLayers contributors. https://openlayers.org

The Python side uses these packages, installed separately (see `requirements.txt`; exact versions in `requirements.lock`): numpy, scipy, numba (BSD), Pillow (HPND), tomlkit (MIT), shapely (BSD), fastapi (MIT), uvicorn (BSD), websockets (BSD), httpx (BSD), mcp (MIT), pytest (MIT). Each keeps its own licence; none is modified or redistributed here.

Build tools for the editor (Vite, TypeScript) are used only at build time.
