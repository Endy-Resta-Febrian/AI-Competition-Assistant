"""Stage 20 integrations: Obsidian (app + obsidian-releases data) and Graphify (CLI).

Honest scope:
* ``obsidian-releases`` is only a release manifest and plugin/theme registry. It holds no Obsidian code and no API.
  We read its JSON files (latest version, plugin lookup). The app itself is the separate installed program.
* Graphify is a separate Python package (``graphifyy``) that we call as a subprocess in its own virtual environment.
Nothing here runs unless you call a command; nothing is uploaded; existing files are never overwritten.
"""
