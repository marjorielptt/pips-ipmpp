import sys
import shutil
import subprocess
from pathlib import Path
import pytest

# Helper to run the interactive shell with a list of commands
def run_interactive_shell(commands: list[str]) -> str:
    """Runs the interactive controller and feeds it a list of commands."""
    base_dir = Path(__file__).parent
    shell_script = base_dir.parent / "interactive_controller.py"

    # Join commands with newlines and add a final exit command just in case
    if commands[-1] not in ("exit", "quit"):
        commands.append("exit")
    input_str = "\n".join(commands) + "\n"

    process = subprocess.run(
        [sys.executable, str(shell_script)],
        input=input_str,
        capture_output=True,
        text=True
    )
    # Return combined stdout and stderr for assertion checks
    return process.stdout + process.stderr

def get_instances_dir(instance):
    """Returns the source and destination instances directories."""
    base_dir = Path(__file__).parent
    instance_src = base_dir / "instances" / instance
    instance_dest = base_dir / "tmp" / "instances" / instance
    return instance_src, instance_dest

@pytest.fixture
def test_env_small(monkeypatch):
    """Sets up a clean, isolated environment for the 'small' instance."""
    src, dest = get_instances_dir("small")
    shutil.copytree(src, dest)
    monkeypatch.chdir(dest)
    yield
    shutil.rmtree(dest.parent.parent)

@pytest.fixture
def test_env_indus(monkeypatch):
    """Sets up a clean, isolated environment for the 'indus89' instance."""
    src, dest = get_instances_dir("indus89")
    shutil.copytree(src, dest)
    monkeypatch.chdir(dest)
    yield
    shutil.rmtree(dest.parent.parent)

def get_objective_value(stdout: str):
    """Extracts the objective function from the shell output."""
    for line in reversed(stdout.splitlines()):
        if line.strip().startswith("Objective value:"):
            parts = line.strip().split(" ")
            return float(parts[2].strip())
    return None

# --- E2E Test Cases ---

def test_shell_read_dec_annotate_split_solve(test_env_small):
    """read small.mps, read small.dec, annotate, split, solve"""
    commands = [
        "read small.mps small.dec",
        "annotate",
        "split",
        "solve",
        "exit"
    ]
    output = run_interactive_shell(commands)

    assert "Successfully read input file" in output
    assert "Annotation successful" in output
    assert "Split successful" in output
    assert get_objective_value(output) == 3.0


def test_shell_read_solve(test_env_small):
    """read small.mps, read small.dec, annotate, split, solve"""
    commands = [
        "read small.mps",
        "solve --blocks 2",
        "exit"
    ]
    output = run_interactive_shell(commands)

    assert get_objective_value(output) == 3.0


def test_shell_read_dec_solve(test_env_small):
    """read small.mps, read small.dec, annotate, split, solve"""
    commands = [
        "read small.mps",
        "read small.dec",
        "solve",
        "exit"
    ]
    output = run_interactive_shell(commands)

    assert get_objective_value(output) == 3.0


def test_shell_read_solve(test_env_small):
    """read small.mps, read small.dec, annotate, split, solve"""
    commands = [
        "read small.mps",
        "solve --blocks 2",
        "exit"
    ]
    output = run_interactive_shell(commands)

    assert get_objective_value(output) == 3.0


def test_shell_read_annotate_blocks_split_solve(test_env_small):
    """read small.mps, annotate with blocks 2, split then solve"""
    commands = [
        "read small.mps",
        "annotate --blocks 2",
        "split",
        "solve",
        "exit"
    ]
    output = run_interactive_shell(commands)

    assert "Successfully read input file" in output
    assert "Annotation successful" in output
    assert "Split successful" in output
    assert get_objective_value(output) == 3.0


def test_shell_read_annotate_split_error(test_env_small):
    """read small.mps, annotate, split, solve (Expect failure without blocks)"""
    commands = [
        "read small.mps",
        "annotate",
        "split",
        "exit"
    ]
    output = run_interactive_shell(commands)
    print(output)

    # We expect this to fail somewhere in the pipeline because blocks aren't set.
    # We verify that a successful objective value is NOT returned.
    assert "Annotation unsuccessful" in output
    assert "Error: No valid .gdx file to split. Please 'read' or 'annotate' first." in output


def test_shell_indus_read_split_solve(test_env_indus):
    """read dump_annot_z_9b.gdx, split, solve"""
    commands = [
        "read dump_annot_z_9b.gdx",
        "split --blocks 9",
        "solve",
        "exit"
    ]
    output = run_interactive_shell(commands)

    assert "Successfully read input file" in output
    assert "Split successful" in output
    # interactive_controller's split updates n_scenarios, so solve inherits blocks automatically
    assert get_objective_value(output) == 114874.0


def test_shell_indus_read_solve(test_env_indus):
    """read dump_annot_z_9b.gdx, solve."""
    # Since reading a GDX directly resets the shell's internal block counter to 0,
    # we must explicitly pass --blocks to the solve command for it to work.
    commands = [
        "read dump_annot_z_9b.gdx",
        "solve --blocks 9",
        "exit"
    ]
    output = run_interactive_shell(commands)

    assert get_objective_value(output) == 114874.0


def test_shell_indus_read_solve_w_split(test_env_indus):
    """read dump_annot_z_9b.gdx, solve."""
    # Since reading a GDX directly resets the shell's internal block counter to 0,
    # we must explicitly pass --blocks to the solve command for it to work.
    commands = [
        "read dump_annot_z_9b.gdx",
        "solve --blocks 9 --split",
        "exit"
    ]
    output = run_interactive_shell(commands)

    assert get_objective_value(output) == 114874.0
