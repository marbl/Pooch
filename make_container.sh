#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$SCRIPT_DIR"

VERSION=${1:-$(<version.txt)}
ENV_NAME=${POOCH_ENV_NAME:-pooch}
ENV_ARCHIVE=${POOCH_ENV_ARCHIVE:-pooch_environment.tar.gz}
DEF_FILE=${POOCH_DEF:-pooch.def}
BASE_IMAGE=${POOCH_BASE_IMAGE:-ubuntu-22.04.sif}
OUTPUT_IMAGE=${POOCH_IMAGE:-pooch_v${VERSION}.sif}

usage() {
    cat <<USAGE
Usage: ./make_container.sh [version]

Build a release Apptainer/Singularity image from the local checkout.

Default version:
  Read from version.txt

Environment variables:
  POOCH_ENV_NAME      Mamba/Conda environment to pack [pooch]
  POOCH_ENV_ARCHIVE   Packed environment tarball [pooch_environment.tar.gz]
  POOCH_DEF           Apptainer definition file [pooch.def]
  POOCH_BASE_IMAGE    Base image used by pooch.def [ubuntu-22.04.sif]
  POOCH_IMAGE         Output SIF image [pooch.<version>.sif]
  APPTAINER           Apptainer executable [apptainer]
  APPTAINER_BUILD_FLAGS
                      Extra flags for "apptainer build"

Examples:
  ./make_container.sh
  ./make_container.sh 0.1.6
  POOCH_IMAGE=pooch.sif ./make_container.sh
  APPTAINER_BUILD_FLAGS=--fakeroot ./make_container.sh
USAGE
}

if [[ ${1:-} == "-h" || ${1:-} == "--help" ]]; then
    usage
    exit 0
fi

if [[ ! -f version.txt ]]; then
    echo "Error: version.txt not found. Run from the Pooch repository root." >&2
    exit 1
fi

if [[ ! $VERSION =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "Error: version must look like 0.1.6, got '$VERSION'." >&2
    exit 1
fi

if [[ ! -f $DEF_FILE ]]; then
    echo "Error: Apptainer definition file not found: $DEF_FILE" >&2
    exit 1
fi

if [[ ! -f $BASE_IMAGE ]]; then
    echo "Error: base image not found: $BASE_IMAGE" >&2
    echo "       pooch.def uses 'Bootstrap: localimage' and 'From: $BASE_IMAGE'." >&2
    exit 1
fi

if [[ -e $OUTPUT_IMAGE ]]; then
    echo "Error: output image already exists: $OUTPUT_IMAGE" >&2
    echo "       Remove it first or set POOCH_IMAGE to a different path." >&2
    exit 1
fi

if ! command -v mamba >/dev/null 2>&1; then
    echo "Error: mamba not found on PATH." >&2
    exit 1
fi

APPTAINER_BIN=${APPTAINER:-apptainer}

if ! command -v "$APPTAINER_BIN" >/dev/null 2>&1; then
    echo "Error: Apptainer executable not found: $APPTAINER_BIN" >&2
    echo "       Set APPTAINER=singularity if this system exposes Singularity only." >&2
    exit 1
fi

echo "Preparing Pooch container"
echo "  Version:      $VERSION"
echo "  Mamba env:    $ENV_NAME"
echo "  Env archive:  $ENV_ARCHIVE"
echo "  Def file:     $DEF_FILE"
echo "  Base image:   $BASE_IMAGE"
echo "  Output image: $OUTPUT_IMAGE"
echo

# pooch.def copies this tarball into /opt and unpacks it as /opt/pooch.
# Rebuild it for every release so the SIF captures the current pooch env.
echo "Packing mamba environment..."
mamba run -n "$ENV_NAME" conda-pack \
    -n "$ENV_NAME" \
    -o "$ENV_ARCHIVE" \
    --force

echo
echo "Building Apptainer image..."
"$APPTAINER_BIN" build \
    ${APPTAINER_BUILD_FLAGS:-} \
    "$OUTPUT_IMAGE" \
    "$DEF_FILE"

echo
echo "Built $OUTPUT_IMAGE"
echo
echo "Smoke test:"
echo "  $APPTAINER_BIN exec $OUTPUT_IMAGE /opt/Pooch/pooch-workflow/pooch-prediction --help"
