# CMSC 411, Fall 2025, Term Project
# No compilation needed for Python — this script just verifies Python 3 is available.

if ! command -v python3 &> /dev/null; then
    echo "Error: python3 is not installed or not in PATH"
    exit 1
fi

echo "Python 3 found: $(python3 --version)"
echo "Simulator is ready to run. See README for usage."
