import pytest
from unittest.mock import patch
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

    def test_parse_sol_file(self, shell, tmp_path):
        """Test that a .sol file is correctly parsed into the solution_data dictionary."""
        # Arrange: Create a temporary mock .sol file
        sol_content = (
            "2 2\n"
            "o0                 -9.9999                 0\n"
            "x1                 1.5000                  -0.5\n"
        )
        sol_file = tmp_path / "test.sol"
        sol_file.write_text(sol_content)

        # Act
        shell._parse_sol_file(str(sol_file))

        # Assert
        assert "o0" in shell.solution_data
        assert "x1" in shell.solution_data
        assert shell.solution_data["x1"]["value"] == 1.5
        assert shell.solution_data["x1"]["dual"] == -0.5

    @patch.object(ControllerShell, "_parse_sol_file")
    @patch("pathlib.Path.exists")
    def test_do_read_sol_file(self, mock_exists, mock_parse, shell):
        """Test that reading a .sol file sets the state and triggers parsing."""
        mock_exists.return_value = True

        # Act
        shell.do_read("output.sol")

        # Assert
        assert "output.sol" in str(shell.sol_file)
        mock_parse.assert_called_once()

    @patch.object(ControllerShell, "_parse_sol_file")
    def test_check_and_load_solution(self, mock_parse, shell):
        """Test that the auto-loader correctly catches the final solve output line."""
        # Arrange
        last_line = "Solution written to /fake/path/my_model.sol"

        # Act
        shell._check_and_load_solution(last_line)

        # Assert
        assert str(shell.sol_file) == "/fake/path/my_model.sol"
        mock_parse.assert_called_once_with("/fake/path/my_model.sol")

    def test_do_solution_printing(self, shell, capsys):
        """Test the do_solution command formatting and argument parsing."""
        # Arrange: Pre-populate the solution state
        shell.solution_data = {
            "x1": {"value": 10.0, "dual": 0.0},
            "x2": {"value": 0.0, "dual": 5.5},
        }

        # Act 1: Print specific variable's value only
        shell.do_solution("value x1")
        captured_value = capsys.readouterr().out
        assert "x1" in captured_value
        assert "10.0" in captured_value
        assert "5.5" not in captured_value  # Ensure duals aren't printed

        # Act 2: Print specific variable's dual only
        shell.do_solution("dual x2")
        captured_dual = capsys.readouterr().out
        assert "x2" in captured_dual
        assert "5.5" in captured_dual
        assert "10.0" not in captured_dual

        # Act 3: Print a missing variable
        shell.do_solution("x3")
        captured_missing = capsys.readouterr().out
        assert "x3" in captured_missing
        assert "-- Not found --" in captured_missing
