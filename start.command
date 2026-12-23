#!/bin/sh
# Double-click this file on macOS. Finder only runs scripts that end in .command.
exec "$(dirname "$0")/start.sh" "$@"
