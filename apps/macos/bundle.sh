#!/bin/bash
set -euo pipefail
cd "$SRCROOT/../.."
set -- --macos --output "$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH/models"
if [[ -n "${LPR_RECOGNIZER:-}" ]]; then set -- "$@" --recognizer "$LPR_RECOGNIZER"; fi
if [ "${CONFIGURATION:-}" = Debug ] && [ -n "${LPR_CANDIDATE:-}" ] && [ ! "$LPR_CANDIDATE" -ef "$PWD/models" ]; then set -- "$@" --candidate "$LPR_CANDIDATE"; fi
/usr/bin/python3 -B -m training.bundle "$@"
