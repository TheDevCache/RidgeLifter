"""RidgeLifter v3 engine (5p): a layer stack of zones composed by fixed rules.

World coordinates are METRES: x east, y NORTH, origin at the SOUTH-WEST corner of the map
(the GIS convention, so a web map in a metre projection needs no flip). Raster samples are
vertices: row 0 is the north edge, column 0 the west edge, extent = (resolution - 1) * mpp.
"""

SCHEMA_VERSION = 2
__version__ = "0.8.0"  # the one version number (v8 E5): shown in the editor's About box and project(action="info"), written into every export's metadata.json and every project file
