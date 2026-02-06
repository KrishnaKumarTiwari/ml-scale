# 🔧 Git Guide - Fraud Detection System

## 📋 Repository Status

✅ **Git initialized and configured**
✅ **Initial commit created**
✅ **All files tracked**
✅ **Ready to push to remote**

---

## 🚀 Quick Start

### View Repository Status

```bash
git status
git log --oneline
```

### Push to GitHub

```bash
# Create a new repository on GitHub, then:

# Add remote
git remote add origin https://github.com/your-username/fraud-detection.git

# Push to main branch
git push -u origin main

# Or push to a different branch
git checkout -b develop
git push -u origin develop
```

---

## 📁 What's Included

### ✅ Git Configuration Files

- **`.gitignore`** - Excludes unnecessary files
  - Python cache files
  - Virtual environments
  - Model checkpoints (*.pt, *.pth)
  - Logs and temporary files
  - IDE configurations
  - OS-specific files

- **`.pre-commit-config.yaml`** - Code quality hooks
  - Black (formatting)
  - Flake8 (linting)
  - isort (import sorting)
  - mypy (type checking)
  - Trailing whitespace removal

- **`.editorconfig`** - Consistent coding styles
  - UTF-8 encoding
  - LF line endings
  - 4-space indentation for Python
  - 2-space indentation for YAML/JSON

### ✅ GitHub Actions Workflows

Located in `.github/workflows/`:

1. **`ci.yml`** - Continuous Integration
   - Runs on push/PR to main/develop
   - Tests on Python 3.8, 3.9, 3.10, 3.11
   - Linting (flake8, black, mypy)
   - Unit tests with coverage
   - Integration tests
   - Docker build validation

2. **`publish.yml`** - Deployment
   - Triggers on release
   - Builds Docker images
   - Publishes to DockerHub
   - Publishes to PyPI

### ✅ GitHub Templates

Located in `.github/`:

- **`ISSUE_TEMPLATE/bug_report.md`** - Bug reports
- **`ISSUE_TEMPLATE/feature_request.md`** - Feature requests
- **`pull_request_template.md`** - PR template

### ✅ Documentation

- **`README.md`** - Main documentation
- **`CONTRIBUTING.md`** - Contribution guidelines
- **`LICENSE`** - MIT License
- **`CHANGELOG.md`** - Version history
- **`IMPLEMENTATION_SUMMARY.md`** - Technical details
- **`UI_README.md`** - UI usage guide
- **`LAUNCH_GUIDE.md`** - Setup instructions

### ✅ Development Tools

- **`Makefile`** - Common commands
- **`setup.py`** - Package configuration
- **`requirements.txt`** - Python dependencies
- **`.gitkeep`** - Empty directory placeholders

---

## 🛠️ Development Workflow

### Setup Pre-commit Hooks

```bash
# Install pre-commit
pip install pre-commit

# Install hooks
pre-commit install

# Run manually
pre-commit run --all-files
```

### Use Makefile Commands

```bash
# Install dependencies
make install

# Install dev dependencies
make install-dev

# Run tests
make test

# Run linters
make lint

# Format code
make format

# Run verification
make verify

# Clean generated files
make clean
```

### Create a Feature Branch

```bash
# Create and switch to new branch
git checkout -b feature/your-feature-name

# Make changes...

# Stage changes
git add .

# Commit with conventional message
git commit -m "feat: add new fraud detection algorithm"

# Push to remote
git push origin feature/your-feature-name
```

### Commit Message Convention

Format: `<type>: <subject>`

**Types:**
- `feat:` - New feature
- `fix:` - Bug fix
- `docs:` - Documentation only
- `style:` - Formatting, no code change
- `refactor:` - Code restructuring
- `test:` - Adding tests
- `chore:` - Maintenance

**Examples:**
```bash
git commit -m "feat: add TensorRT optimization"
git commit -m "fix: resolve cache connection timeout"
git commit -m "docs: update API documentation"
git commit -m "test: add integration tests for serving"
```

---

## 🔄 Common Git Operations

### Update from Main

```bash
git checkout main
git pull origin main
git checkout your-branch
git rebase main
```

### Create a Release

```bash
# Update CHANGELOG.md first

# Tag the release
git tag -a v1.0.0 -m "Release version 1.0.0"

# Push tag
git push origin v1.0.0

# GitHub Actions will automatically build and publish
```

### Fix a Mistake

```bash
# Undo last commit (keep changes)
git reset --soft HEAD~1

# Undo last commit (discard changes)
git reset --hard HEAD~1

# Amend last commit
git commit --amend -m "new message"

# Unstage file
git restore --staged <file>

# Discard changes in file
git restore <file>
```

---

## 📊 Repository Statistics

```bash
# File count
git ls-files | wc -l

# Commit count
git rev-list --count HEAD

# Contributors
git shortlog -sn

# Lines of code
git ls-files | grep '\.py$' | xargs wc -l
```

---

## 🔍 GitHub Repository Setup

### Step 1: Create GitHub Repository

1. Go to https://github.com/new
2. Name: `fraud-detection-deepfm`
3. Description: "Real-time fraud detection using Deep FM"
4. Public or Private
5. **DON'T** initialize with README (we already have one)
6. Click "Create repository"

### Step 2: Push to GitHub

```bash
# Add remote
git remote add origin https://github.com/YOUR-USERNAME/fraud-detection-deepfm.git

# Verify remote
git remote -v

# Push main branch
git push -u origin main

# Push all tags
git push --tags
```

### Step 3: Configure GitHub Settings

#### Branch Protection (Settings → Branches)
- Protect `main` branch
- Require PR reviews
- Require status checks (CI)
- Enforce linear history

#### Secrets (Settings → Secrets)
Add these for CI/CD:
- `DOCKERHUB_USERNAME`
- `DOCKERHUB_TOKEN`
- `PYPI_API_TOKEN`

#### Topics (About section)
Add tags:
- `fraud-detection`
- `deep-learning`
- `pytorch`
- `fastapi`
- `streamlit`
- `machine-learning`
- `adtech`

### Step 4: Create Initial Release

1. Go to Releases → Draft new release
2. Tag: `v1.0.0`
3. Title: "Fraud Detection System v1.0.0"
4. Description: Copy from CHANGELOG.md
5. Publish release

---

## 📦 What's NOT in Git

These files are excluded (in `.gitignore`):

- **Model checkpoints** (*.pt, *.pth) - Too large
- **Training logs** - Generated files
- **Cache files** - Python/PyTorch cache
- **Virtual environments** - Local setup
- **Data files** - Should be stored separately
- **IDE configs** - Personal preferences
- **OS files** (.DS_Store, Thumbs.db)

**How to share models:**
- Use Git LFS for models < 100MB
- Use cloud storage (S3, GCS) for larger models
- Document download links in README

---

## 🤝 Contributing

See `CONTRIBUTING.md` for detailed guidelines.

**Quick summary:**
1. Fork the repo
2. Create feature branch
3. Make changes with tests
4. Run `make test` and `make lint`
5. Commit with conventional messages
6. Push and create PR
7. Address review feedback

---

## 📝 Git Best Practices

### ✅ Do's

- ✅ Write clear commit messages
- ✅ Commit often, push regularly
- ✅ Use feature branches
- ✅ Run tests before committing
- ✅ Keep commits focused
- ✅ Update CHANGELOG.md
- ✅ Use pre-commit hooks

### ❌ Don'ts

- ❌ Commit secrets or credentials
- ❌ Commit large binary files
- ❌ Force push to main
- ❌ Commit without testing
- ❌ Use vague commit messages
- ❌ Commit generated files
- ❌ Mix unrelated changes

---

## 🔐 Security

### Secrets Management

```bash
# Check for committed secrets
git secrets --scan

# Remove sensitive file from history
git filter-branch --force --index-filter \
  'git rm --cached --ignore-unmatch path/to/secret' \
  --prune-empty --tag-name-filter cat -- --all
```

### .env File (NEVER COMMIT!)

```bash
# Create .env for local development
cat > .env << EOF
REDIS_HOST=localhost
REDIS_PORT=6379
API_KEY=your-secret-key
EOF

# It's already in .gitignore ✅
```

---

## 📊 GitHub Actions Status

After pushing, check:
- **Actions tab** - View CI/CD runs
- **Green checkmarks** - All tests pass
- **Coverage report** - Codecov badge

Add badges to README:
```markdown
![CI](https://github.com/user/repo/workflows/CI/badge.svg)
![Coverage](https://codecov.io/gh/user/repo/branch/main/graph/badge.svg)
```

---

## 🎯 Next Steps

1. **Push to GitHub**
   ```bash
   git remote add origin https://github.com/your-username/fraud-detection.git
   git push -u origin main
   ```

2. **Set up CI/CD**
   - Configure GitHub secrets
   - Enable GitHub Actions
   - Add status badges

3. **Create first release**
   - Tag v1.0.0
   - Write release notes
   - Publish

4. **Invite collaborators**
   - Add team members
   - Set up branch protection
   - Configure notifications

---

## 🆘 Help

```bash
# Git help
git help <command>

# Common commands
git status              # Check status
git log --oneline      # View history
git diff               # See changes
git branch -a          # List branches
git remote -v          # Show remotes

# Undo operations
git reflog             # View all changes
git reset HEAD~1       # Undo last commit
git checkout -- <file> # Discard changes
```

---

**🎉 Your repository is now Git-ready and production-grade!**

For questions, see `CONTRIBUTING.md` or open an issue.
