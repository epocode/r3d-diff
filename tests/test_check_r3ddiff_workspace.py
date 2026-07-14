import unittest

from tools.check_r3ddiff_workspace import choose_primary, parse_worktrees


class WorkspaceCheckTest(unittest.TestCase):
    def test_parse_worktrees_preserves_branch_and_detached_state(self):
        parsed = parse_worktrees(
            """worktree /repo
HEAD aaaaa
branch refs/heads/main

worktree /repo-linked
HEAD bbbbb
detached
"""
        )

        self.assertEqual(parsed[0]["path"], "/repo")
        self.assertEqual(parsed[0]["branch"], "refs/heads/main")
        self.assertEqual(parsed[1]["path"], "/repo-linked")
        self.assertTrue(parsed[1]["detached"])

    def test_choose_primary_prefers_main_worktree(self):
        worktrees = [
            {"path": "/linked", "detached": True},
            {"path": "/primary", "branch": "refs/heads/main"},
        ]
        self.assertEqual(choose_primary(worktrees)["path"], "/primary")

    def test_choose_primary_falls_back_to_first_worktree(self):
        worktrees = [{"path": "/first"}, {"path": "/second"}]
        self.assertEqual(choose_primary(worktrees)["path"], "/first")


if __name__ == "__main__":
    unittest.main()
