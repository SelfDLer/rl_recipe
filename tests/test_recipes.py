"""Repository-level checks for templates, docs, links, and archived models."""

import unittest
from pathlib import Path

from tools.recipe import check_links, check_repo

ROOT = Path(__file__).resolve().parents[1]


class RepoHealthTest(unittest.TestCase):
    def test_repo_check_passes_with_strict_index(self):
        errors = check_repo(ROOT, strict_index=True)
        self.assertEqual(errors, [], f"Repo check failed:\n" + "\n".join(errors))

    def test_top_level_docs_have_no_broken_relative_links(self):
        errors: list[str] = []
        for rel in ("README.md", "AGENTS.md", "models/README.md", "templates/README.md"):
            check_links(ROOT / rel, ROOT, errors)
        self.assertEqual(errors, [], f"Broken links:\n" + "\n".join(errors))


if __name__ == "__main__":
    unittest.main()
