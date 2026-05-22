#!/usr/bin/env bash
# Quick start script for LLM evaluation

set -e

echo "🚀 LLM Evaluation Harness - Quick Start"
echo "======================================="

# Check Python version
python3 --version

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

source venv/bin/activate
echo "✓ Virtual environment activated"

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt
echo "✓ Dependencies installed"

# Copy config template
if [ ! -f "config.yaml" ]; then
    echo "Creating config from template..."
    cp config.example.yaml config.yaml
    echo "⚠️  IMPORTANT: Edit config.yaml and add your OpenRouter API key"
    echo "   Get one at: https://openrouter.io"
else
    echo "✓ config.yaml exists"
fi

# Create output directory
mkdir -p eval_results
echo "✓ Output directory ready"

echo ""
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "  1. Edit config.yaml with your OpenRouter API key"
echo "  2. Choose which models to test (or keep defaults)"
echo "  3. Run: python3 eval_harness.py"
echo ""
echo "This will:"
echo "  - Run ~30 tasks across all configured models"
echo "  - Measure pass rate, latency, token usage"
echo "  - Generate composite scores"
echo "  - Save results to eval_results/"
echo ""
