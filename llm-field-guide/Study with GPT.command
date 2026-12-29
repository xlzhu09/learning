#!/bin/zsh -i
cd "${0:A:h}" || exit 1
exec python3 guide_server.py "$@"
