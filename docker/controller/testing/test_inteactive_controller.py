import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path
from interactive_controller import ControllerShell


@pytest.fixture
def shell():
    """Fixture to provide a fresh ControllerShell instance."""
    app = ControllerShell()
    return app


class TestControllerShellUnit:
    @patch("pathlib.Path.exists")
    def test_do_read_valid_files(self, mock_exists, shell):
        """Test reading valid .mps and .dec files updates state."""
        mock_exists.return_value = True  # Pretend all files exist

        # Act
        shell.do_read("problem.mps data.dec")

        # Assert
        assert "problem.mps" in str(shell.input_file)
        assert "data.dec" in str(shell.dec_file)
        assert shell.is_split is False

    def test_do_read_filestem_split_logic(self, shell):
        """Test the logic where a filestem is provided and problem0.gdx exists."""

        # Setup mock to return False for exact match, but True for 'stem0.gdx'
        def exists_side_effect(path_arg):
            # If the path ends with '0.gdx', pretend it exists
            return str(path_arg).endswith("0.gdx")

        # We patch the specific exists check logic
        with patch(
            "interactive_controller.Path.exists", autospec=True, side_effect=exists_side_effect
        ):
            shell.do_read("problem_stem")

            assert "problem_stem" in str(shell.input_file)
            assert shell.is_split is False

    @patch.object(ControllerShell, "_run_controller_command")
    def test_do_annotate(self, mock_run_cmd, shell):
        """Test annotation correctly parses the output from the controller script."""
        # Arrange
        shell.input_file = Path("/fake/dir/problem.mps")
        mock_run_cmd.return_value = (
            "Annotated GDX file: /fake/dir/problem_annot.gdx with 4 blocks"  # Simulated stdout
        )

        # Act
        shell.do_annotate("--blocks 4")

        # Assert
        mock_run_cmd.assert_called_once_with(["annotate", "/fake/dir/problem.mps", "--blocks", "4"])
        print(shell.annotated_gdx)
        assert str(shell.annotated_gdx) == "/fake/dir/problem_annot.gdx"
        assert shell.num_blocks == 4

    def test_precmd_auto_expansion(self, shell):
        """Test that partial commands are expanded correctly."""
        # Act & Assert
        assert shell.precmd("re problem.mps") == "read problem.mps"
        assert shell.precmd("ann") == "annotate"
        assert shell.precmd("ex") == "exit"

    def test_precmd_ambiguous(self, shell):
        """Test that ambiguous commands are ignored/handled."""
        # Both 'split' and 'solve' start with 's'
        result = shell.precmd("s")
        # Precmd returns an empty string for ambiguous commands in your implementation
        assert result == ""
