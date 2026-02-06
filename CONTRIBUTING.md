# Contributing to Fraud Detection System

Thank you for your interest in contributing! 🎉

## Table of Contents
- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Making Changes](#making-changes)
- [Testing](#testing)
- [Submitting Changes](#submitting-changes)
- [Style Guide](#style-guide)

## Code of Conduct

This project follows a Code of Conduct. By participating, you are expected to uphold this code. Please be respectful and constructive in all interactions.

## Getting Started

1. **Fork the repository**
2. **Clone your fork**
   ```bash
   git clone https://github.com/your-username/fraud-detection.git
   cd fraud-detection
   ```
3. **Add upstream remote**
   ```bash
   git remote add upstream https://github.com/original-org/fraud-detection.git
   ```

## Development Setup

### Prerequisites
- Python 3.8+
- Docker (for Redis)
- GPU (optional, for faster training)

### Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -r ui/requirements.txt

# Install development dependencies
pip install pytest pytest-cov black flake8 mypy isort

# Verify installation
python verify_implementation.py
```

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=. --cov-report=html

# Run specific test file
pytest tests/test_model.py -v

# Run linting
flake8 .
black --check .
mypy .
```

## Making Changes

### Branch Naming

- `feature/` - New features (e.g., `feature/add-risk-score`)
- `fix/` - Bug fixes (e.g., `fix/latency-issue`)
- `docs/` - Documentation (e.g., `docs/update-readme`)
- `refactor/` - Code refactoring (e.g., `refactor/optimize-cache`)
- `test/` - Test additions (e.g., `test/add-integration-tests`)

### Workflow

1. **Create a branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes**
   - Write clear, readable code
   - Follow the style guide
   - Add tests for new features
   - Update documentation

3. **Commit your changes**
   ```bash
   git add .
   git commit -m "Add feature: description"
   ```

   Commit message format:
   ```
   <type>: <subject>

   <body>

   <footer>
   ```

   Types:
   - `feat:` - New feature
   - `fix:` - Bug fix
   - `docs:` - Documentation
   - `style:` - Formatting
   - `refactor:` - Code restructuring
   - `test:` - Adding tests
   - `chore:` - Maintenance

4. **Push to your fork**
   ```bash
   git push origin feature/your-feature-name
   ```

5. **Create a Pull Request**
   - Use a clear title
   - Describe what you changed and why
   - Reference any related issues
   - Add screenshots for UI changes

## Testing

### Unit Tests

```bash
# Test models
pytest tests/test_model.py -v

# Test features
pytest tests/test_features.py -v
```

### Integration Tests

```bash
# Test API
pytest tests/test_serving.py -v
```

### Performance Tests

```bash
# Benchmark model
python tests/benchmark.py --checkpoint checkpoints/best_model.pt
```

### Manual Testing

```bash
# Test UI
streamlit run ui/streamlit_app.py

# Test API
uvicorn serving.api:app --reload
# Visit http://localhost:8000/docs
```

## Submitting Changes

### Pull Request Checklist

- [ ] Code follows the style guide
- [ ] Tests pass (`pytest tests/ -v`)
- [ ] New tests added for new features
- [ ] Documentation updated
- [ ] No unnecessary files included
- [ ] Commit messages are clear
- [ ] PR description is complete

### PR Review Process

1. Automated checks run (tests, linting)
2. Code review by maintainers
3. Address feedback
4. Approval and merge

## Style Guide

### Python Code

We follow PEP 8 with some modifications:

```python
# Good
def predict_fraud(features: np.ndarray) -> float:
    """
    Predict fraud probability.

    Args:
        features: Input feature array

    Returns:
        Fraud probability [0, 1]
    """
    return model.predict(features)

# Bad
def predict(f):
    return model.predict(f)
```

### Code Formatting

Use `black` for automatic formatting:

```bash
# Format all Python files
black .

# Check formatting
black --check .
```

### Import Order

Use `isort` for import organization:

```bash
# Sort imports
isort .

# Check import order
isort --check-only .
```

### Type Hints

Use type hints for all functions:

```python
from typing import List, Optional, Dict

def process_batch(
    data: List[Dict[str, Any]],
    threshold: float = 0.5
) -> List[bool]:
    """Process a batch of requests."""
    ...
```

### Documentation

- All modules need docstrings
- All classes need docstrings
- All public functions need docstrings
- Use Google-style docstrings

```python
def train_model(
    dataset: Dataset,
    num_epochs: int = 10,
    learning_rate: float = 0.001
) -> nn.Module:
    """
    Train the fraud detection model.

    Args:
        dataset: Training dataset
        num_epochs: Number of training epochs
        learning_rate: Learning rate for optimizer

    Returns:
        Trained PyTorch model

    Raises:
        ValueError: If dataset is empty

    Example:
        >>> model = train_model(dataset, num_epochs=5)
        >>> predictions = model.predict(test_data)
    """
    ...
```

## Project Structure

When adding new files, follow this structure:

```
fraud-detection-engine/
├── models/          # Model architectures
├── features/        # Feature engineering
├── data/            # Data loading
├── training/        # Training pipelines
├── serving/         # API and inference
├── tests/           # All tests
├── scripts/         # Helper scripts
├── config/          # Configuration files
├── ui/              # Web interface
└── docs/            # Documentation
```

## Areas We Need Help

- [ ] Additional fraud detection algorithms
- [ ] More comprehensive tests
- [ ] Documentation improvements
- [ ] Performance optimizations
- [ ] UI/UX enhancements
- [ ] Example notebooks
- [ ] Deployment guides

## Questions?

- Open an issue for bugs or features
- Start a discussion for questions
- Email: fraud-detection@example.com

## Recognition

Contributors will be recognized in:
- README.md contributors section
- Release notes
- Project website

Thank you for contributing! 🚀
