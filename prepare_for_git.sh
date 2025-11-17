#!/bin/bash

# Prepare TIMIT project for Git upload
# This script selectively copies files and creates necessary structure

echo "=================================================="
echo "Preparing TIMIT-speaker project for Git upload"
echo "=================================================="

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check if we're in the correct directory
if [ ! -f "config.py" ]; then
    echo -e "${RED}Error: config.py not found. Are you in the project root?${NC}"
    exit 1
fi

echo -e "${BLUE}Step 1: Checking required files...${NC}"

REQUIRED_FILES=(
    "config.py"
    "feature_extraction.py"
    "train_gmm.py"
    "gmm_analysis.py"
    "visualization.py"
    "visualization_interactive.py"
    "train.py"
    "test_pipeline.py"
    "requirements.txt"
    "utils/phoneme_mapper.py"
    "utils/__init__.py"
)

for file in "${REQUIRED_FILES[@]}"; do
    if [ -f "$file" ]; then
        echo -e "${GREEN}✓${NC} $file"
    else
        echo -e "${RED}✗${NC} $file (missing)"
    fi
done

echo ""
echo -e "${BLUE}Step 2: Cleaning sensitive information from config.py...${NC}"

# Create a git-safe version of config.py
if [ -f "config.py" ]; then
    # Backup original
    cp config.py config.py.backup
    
    # Replace absolute paths with placeholders
    sed -i.tmp 's|DATA_ROOT = ".*"|DATA_ROOT = "/path/to/TIMIT/data/TRAIN"  # Update this path|' config.py
    sed -i.tmp 's|PROJECT_ROOT = ".*"|PROJECT_ROOT = "/path/to/project"  # Update this path|' config.py
    
    rm -f config.py.tmp
    
    echo -e "${GREEN}✓${NC} config.py cleaned (backup saved as config.py.backup)"
else
    echo -e "${RED}✗${NC} config.py not found"
fi

echo ""
echo -e "${BLUE}Step 3: Checking .gitignore...${NC}"

if [ -f ".gitignore" ]; then
    echo -e "${GREEN}✓${NC} .gitignore exists"
else
    echo -e "${RED}✗${NC} .gitignore missing (please create it)"
fi

echo ""
echo -e "${BLUE}Step 4: Checking README.md...${NC}"

if [ -f "README.md" ]; then
    echo -e "${GREEN}✓${NC} README.md exists"
else
    echo -e "${RED}✗${NC} README.md missing (please create it)"
fi

echo ""
echo -e "${BLUE}Step 5: Checking for large files (should NOT be in repo)...${NC}"

# Check if large directories exist
LARGE_DIRS=("gmm_env" "features" "speaker_gmms" "TIMIT_data" "test_results")

for dir in "${LARGE_DIRS[@]}"; do
    if [ -d "$dir" ]; then
        size=$(du -sh "$dir" | cut -f1)
        echo -e "${RED}⚠${NC}  $dir exists ($size) - will be ignored by .gitignore"
    fi
done

echo ""
echo -e "${BLUE}Step 6: Listing files that WILL be uploaded...${NC}"

# Simulate git add (dry run)
git add -n . 2>/dev/null | head -20

echo ""
echo -e "${GREEN}=================================================="
echo "Preparation complete!"
echo "=================================================="
echo ""
echo "Next steps:"
echo "1. Review the files listed above"
echo "2. Run: git status"
echo "3. If looks good, run: git add ."
echo "4. Then: git commit -m 'Initial commit'"
echo ""
echo -e "To restore original config.py: ${BLUE}mv config.py.backup config.py${NC}"
echo ""
