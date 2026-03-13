#!/bin/bash
# Setup script for DCGAN Face Generation Project (Linux/Mac)

echo "===================================="
echo "DCGAN Face Generation - Setup"
echo "===================================="
echo ""

# Check Python installation
echo "[1/5] Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    echo "Error: Python3 is not installed"
    echo "Please install Python 3.8 or higher"
    exit 1
fi
python3 --version
echo ""

# Create virtual environment (optional but recommended)
echo "[2/5] Do you want to create a virtual environment? (y/n)"
read create_venv
if [ "$create_venv" = "y" ] || [ "$create_venv" = "Y" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "Virtual environment created!"
    echo "Activating virtual environment..."
    source venv/bin/activate
    echo ""
fi

# Install dependencies
echo "[3/5] Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "Error: Failed to install dependencies"
    exit 1
fi
echo "Dependencies installed successfully!"
echo ""

# Create necessary directories
echo "[4/5] Creating project directories..."
mkdir -p dataset checkpoints outputs logs
echo "Directories created!"
echo ""

# Test model architecture
echo "[5/5] Testing model architecture..."
python test_models.py
if [ $? -ne 0 ]; then
    echo "Warning: Model tests failed. Please check the errors above."
else
    echo "Model tests passed!"
fi
echo ""

echo "===================================="
echo "Setup Complete!"
echo "===================================="
echo ""
echo "Next Steps:"
echo "1. Download the CelebA dataset (see DATASET_INSTRUCTIONS.md)"
echo "2. Place dataset in './dataset/' folder"
echo "3. Run: python train.py"
echo ""
echo "For more information, see README.md"
echo ""
