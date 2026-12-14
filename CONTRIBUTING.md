# Contributing to RAG-Decision-System

Thank you for contributing! Please follow these guidelines to keep the repository clean and maintainable.

## Branching

Create short-lived branches from `main` using one of the following prefixes:

- `feat/<topic>` — new features or capabilities
- `fix/<topic>` — bug fixes
- `chore/<topic>` — tooling, CI, dependencies, or maintenance
- `docs/<topic>` — documentation updates

## Commit Messages

Use [Conventional Commits](https://www.conventionalcommits.org/):

```text
<type>(<scope>): <imperative summary>
```

Examples:
- `feat(retrieval): add hybrid BM25 + dense scoring`
- `fix(api): handle empty policy document gracefully`
- `chore(ci): add ruff and pytest workflow`
- `docs(readme): update quickstart instructions`

## Pull Requests

1. Ensure `ruff check .` and `pytest` pass locally.
2. Fill out the PR template completely.
3. Never commit secrets, `.env` files, or credentials.
4. Keep PRs focused and small.
