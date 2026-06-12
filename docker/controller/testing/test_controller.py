import os
import subprocess
from pathlib import Path
import typer
from typer.testing import CliRunner
import pytest

# Import your app and components from the script
from controller import app, Config, get_n_blocks_from_dec, run_command

runner = CliRunner()

IN_DOCKER = os.getenv("IN_DOCKER", "False") == "True"

# --- Unit Tests for Utility Functions ---


def test_config_gams_dir(mocker):
    """Test that Config correctly retrieves and caches the GAMS directory."""
    # Mock subprocess.run to return a fake path without running gamspy
    mock_result = mocker.Mock(stdout="/mocked/gams/dir\n")
    mocker.patch("subprocess.run", return_value=mock_result)

    config = Config()
    assert config.gams_dir == Path("/mocked/gams/dir")
    # Access it again to ensure it uses the cached version (subprocess.run called only once)
    _ = config.gams_dir
    subprocess.run.assert_called_once()


def test_get_n_blocks_from_dec(tmp_path):
    """Test reading the NBLOCKS value from a .dec file."""
    dec_file = tmp_path / "problem.dec"
    dec_file.write_text("Some header info\nNBLOCKS\n12\nSome footer info\n")

    assert get_n_blocks_from_dec(dec_file) == 12


def test_get_n_blocks_missing_marker(tmp_path):
    """Test behavior when NBLOCKS marker is missing."""
    dec_file = tmp_path / "problem.dec"
    dec_file.write_text("Just some text\nWithout the marker\n")

    # We expect a typer.Exit because it is raised on error
    with pytest.raises(typer.Exit):
        get_n_blocks_from_dec(dec_file)


# --- Integration Tests for CLI Commands ---


def test_annotate_no_dec(mocker, tmp_path):
    """Test the 'annotate' command without a DEC file."""

    # Mock run_command to simulate pipstools outputting the 'Wrote file...' string
    def mock_run_command(cmd, env=None, output_handler=None, data=None):
        if output_handler:
            output_handler("Wrote file output_4b.gdx\n", data)

    mocker.patch("controller.run_command", side_effect=mock_run_command)

    input_file = tmp_path / "test.mps"
    input_file.touch()

    result = runner.invoke(app, ["annotate", str(input_file), "-b", "4"])

    assert result.exit_code == 0
    assert "Annotated GDX file: output_4b.gdx with 4 blocks" in result.stdout


def test_annotate_with_dec(mocker, tmp_path):
    """Test the 'annotate' command with a DEC file."""
    mock_run = mocker.patch("controller.run_command")
    mocker.patch("controller.get_n_blocks_from_dec", return_value=8)

    # Needs to be mocked to avoid actual subprocess calls in Config
    mocker.patch("controller.config._get_gams_dir", return_value=Path("/gams"))

    input_file = tmp_path / "test.mps"
    input_file.touch()
    dec_file = tmp_path / "test.dec"
    dec_file.touch()

    result = runner.invoke(app, ["annotate", str(input_file), "--dec-file", str(dec_file)])

    assert result.exit_code == 0
    assert "test_8b.gdx with 8 blocks" in result.stdout
    assert mock_run.call_count == 2  # Called for mps2gms and gams


def test_split(mocker, tmp_path):
    """Test the 'split' command intercepting gmspipscall."""

    def mock_run_command(cmd, env=None, output_handler=None, data=None):
        if output_handler:
            # Simulate the output from gmschk
            output_handler("gmspipscall: mpirun -n 4 gmspips 4 test_4b\n", data)

    mocker.patch("controller.run_command", side_effect=mock_run_command)

    gdx_file = tmp_path / "test_4b.gdx"
    gdx_file.touch()

    result = runner.invoke(app, ["split", str(gdx_file), "-b", "4"])

    assert result.exit_code == 0

    command = "cli" if IN_DOCKER else "python controller.py"
    assert f"{command} solve --blocks 4 test_4b" in result.stdout


def test_solve_with_mpi(mocker):
    """Test the 'solve' command constructing the correct MPI execution call."""
    mock_run = mocker.patch("controller.run_command")

    result = runner.invoke(app, ["solve", "my_problem", "-b", "4", "--mpi", "4"])

    assert result.exit_code == 0
    mock_run.assert_called_once()

    # Check the command passed to run_command
    cmd_called = mock_run.call_args[0][0]
    assert "mpirun" in cmd_called
    assert "-n" in cmd_called
    assert "4" in cmd_called
    assert "my_problem" in cmd_called


def test_config_gams_dir_error(mocker):
    """Test that Config correctly handles an error when finding the GAMS directory."""
    mocker.patch("subprocess.run", side_effect=FileNotFoundError("gamspy not found"))
    config = Config()
    with pytest.raises(typer.Exit):
        config.gams_dir


def test_annotate_no_input_file():
    """Test 'annotate' when no input file is provided."""
    result = runner.invoke(app, ["annotate"])
    assert result.exit_code != 0
    assert "Error: Missing argument 'INPUT_FILE'." in result.stderr


def test_annotate_dec_with_extra_args(mocker, tmp_path):
    """Test 'annotate' with --dec-file and extra arguments."""
    input_file = tmp_path / "test.mps"
    input_file.touch()
    dec_file = tmp_path / "test.dec"
    dec_file.touch()
    mocker.patch("controller.config._get_gams_dir", return_value=Path("/gams"))
    mocker.patch("controller.get_n_blocks_from_dec", return_value=8)
    mocker.patch("controller.run_command")
    result = runner.invoke(app, ["annotate", str(input_file), "--dec-file", str(dec_file), "extra"])
    assert result.exit_code == 0
    assert "Warning: Extra arguments are ignored when --dec-file is used." in result.stderr


def test_annotate_dec_with_wrong_file_type(tmp_path):
    """Test 'annotate' with --dec-file and a non-MPS input file."""
    input_file = tmp_path / "test.txt"
    input_file.touch()
    dec_file = tmp_path / "test.dec"
    dec_file.touch()
    result = runner.invoke(app, ["annotate", str(input_file), "--dec-file", str(dec_file)])
    assert result.exit_code != 0
    assert "Error: --dec-file expects an .mps{.gz} or .lp{.gz} input file." in result.stderr


def test_solve_with_mpi_lt_2(mocker):
    """Test the 'solve' command with --mpi < 2."""
    mock_run = mocker.patch("controller.run_command")
    result = runner.invoke(app, ["solve", "my_problem", "-b", "4", "--mpi", "1"])
    assert result.exit_code == 0
    assert "Warning: --mpi should be >= 2 for parallel execution." in result.stderr
    mock_run.assert_called_once()


def test_solve_with_hsl_lib(mocker, tmp_path):
    """Test the 'solve' command with --hsl-lib."""
    mock_run = mocker.patch("controller.run_command")
    hsl_dir = tmp_path / "hsl"
    hsl_dir.mkdir()
    result = runner.invoke(app, ["solve", "my_problem", "-b", "4", "--hsl-lib", str(hsl_dir)])
    assert result.exit_code == 0
    mock_run.assert_called_once()
    # Check that LD_LIBRARY_PATH is set in the environment
    env = mock_run.call_args[1].get("env")
    assert env is not None
    assert "LD_LIBRARY_PATH" in env
    assert str(hsl_dir.resolve()) in env["LD_LIBRARY_PATH"]


def test_run_command_failure(mocker):
    """Test that run_command raises typer.Exit on command failure."""
    # Mock subprocess.Popen to return a process with a non-zero return code
    mock_process = mocker.Mock()
    mock_process.stdout.readline.return_value = ""
    mock_process.returncode = 1
    mocker.patch("subprocess.Popen", return_value=mock_process)

    with pytest.raises(typer.Exit) as e:
        run_command(["ls", "-l"])
    assert e.value.exit_code == 1


def test_split_with_extra_args(mocker, tmp_path):
    """Test the 'split' command with extra arguments."""

    def mock_run_command(cmd, env=None, output_handler=None, data=None):
        if output_handler:
            # Simulate the output from gmschk
            output_handler("gmspipscall: mpirun -n 4 gmspips 4 test_4b extra\n", data)
            output_handler("some other line\n", data)

    mocker.patch("controller.run_command", side_effect=mock_run_command)

    gdx_file = tmp_path / "test_4b.gdx"
    gdx_file.touch()

    result = runner.invoke(app, ["split", str(gdx_file), "-b", "4", "--", "extra"])

    assert result.exit_code == 0
    command = "cli" if IN_DOCKER else "python controller.py"
    assert f"{command} solve --blocks 4 test_4b ...\n" in result.stdout
    assert "some other line\n" in result.stdout


def test_solve_with_hsl_lib_and_existing_ld_path(mocker, tmp_path):
    """Test the 'solve' command with --hsl-lib and an existing LD_LIBRARY_PATH."""
    mock_run = mocker.patch("controller.run_command")
    mocker.patch.dict("os.environ", {"LD_LIBRARY_PATH": "/existing/path"})
    hsl_dir = tmp_path / "hsl"
    hsl_dir.mkdir()
    result = runner.invoke(app, ["solve", "my_problem", "-b", "4", "--hsl-lib", str(hsl_dir)])
    assert result.exit_code == 0
    mock_run.assert_called_once()
    # Check that LD_LIBRARY_PATH is set in the environment
    env = mock_run.call_args[1].get("env")
    assert env is not None
    assert "LD_LIBRARY_PATH" in env
    assert f"/existing/path:{hsl_dir.resolve()}" in env["LD_LIBRARY_PATH"]


def test_run_command_no_output_handler(mocker, capsys):
    """Test that run_command prints to stdout when no output handler is provided."""
    mock_process = mocker.Mock()
    mock_process.stdout.readline.side_effect = ["line 1\n", "line 2\n", ""]
    mock_process.returncode = 0
    mocker.patch("subprocess.Popen", return_value=mock_process)

    run_command(["ls", "-l"])

    captured = capsys.readouterr()
    assert "line 1\n" in captured.out
    assert "line 2\n" in captured.out


def test_run_command_no_output_handler_with_content(mocker, capsys):
    """Test that run_command prints to stdout when no output handler is provided."""
    mock_process = mocker.Mock()
    mock_process.stdout.readline.side_effect = ["line 1\n", "line 2\n", ""]
    mock_process.returncode = 0
    mocker.patch("subprocess.Popen", return_value=mock_process)

    run_command(["ls", "-l"])

    captured = capsys.readouterr()
    assert "line 1\n" in captured.out
    assert "line 2\n" in captured.out
