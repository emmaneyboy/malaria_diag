#!/bin/sh
set -eu

GRADLE_VERSION=8.7
GRADLE_USER_HOME="${GRADLE_USER_HOME:-$HOME/.gradle}"
DIST_DIR="$GRADLE_USER_HOME/wrapper/dists/gradle-$GRADLE_VERSION-bin/local"
GRADLE_HOME="$DIST_DIR/gradle-$GRADLE_VERSION"

if [ ! -x "$GRADLE_HOME/bin/gradle" ]; then
    mkdir -p "$DIST_DIR"
    ARCHIVE="$DIST_DIR/gradle-$GRADLE_VERSION-bin.zip"
    curl --fail --location --retry 3 \
        "https://services.gradle.org/distributions/gradle-$GRADLE_VERSION-bin.zip" \
        --output "$ARCHIVE"
    unzip -q "$ARCHIVE" -d "$DIST_DIR"
    rm -f "$ARCHIVE"
fi

exec "$GRADLE_HOME/bin/gradle" "$@"
