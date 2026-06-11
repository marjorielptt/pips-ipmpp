import sys
import shutil
from pathlib import Path

from _pytest.main import normalize_collection_arguments
import pytest
from typer.testing import CliRunner

# Add the parent directory to sys.path so we can import controller
sys.path.insert(0, str(Path(__file__).parent.parent))

from controller import app

runner = CliRunner()


def get_instances_dir(instance):
    """
    returns the source and destination instances directories
    """
    # Define paths based on your directory structure
    base_dir = Path(__file__).parent
    instance_src = base_dir / "instances" / instance
    instance_dest = base_dir / "tmp" / "instances" / instance

    return instance_src, instance_dest


@pytest.fixture
def test_env_small(monkeypatch):
    """
    Sets up a clean, isolated environment for each test.
    Copies the 'instances' folder into a temporary directory and changes
    the current working directory to it. Pytest cleans this up automatically.
    """
    src, dest = get_instances_dir("small")

    # Copy all instances to the temporary directory
    shutil.copytree(src, dest)

    monkeypatch.chdir(dest)

    yield

    shutil.rmtree(dest.parent.parent)


@pytest.fixture
def test_env_indus(monkeypatch):
    """
    Sets up a clean, isolated environment for each test.
    Copies the 'instances' folder into a temporary directory and changes
    the current working directory to it. Pytest cleans this up automatically.
    """
    src, dest = get_instances_dir("indus89")

    # Copy all instances to the temporary directory
    shutil.copytree(src, dest)

    monkeypatch.chdir(dest)

    yield

    shutil.rmtree(dest.parent.parent)


def get_output_info(stdout: str):
    """Helper to extract the (annotated_gdx, blocks) tuple from controller stdout."""
    for line in reversed(stdout.splitlines()):
        if line.startswith("Annotated GDX"):
            parts = line.strip().split(" ")
            if len(parts) > 5:
                return parts[3], parts[5]
    return "unknown.gdx", "0"


def get_objective_value(stdout: str):
    """extracts the objective function from the solve method"""
    for line in reversed(stdout.splitlines()):
        if line.startswith("Objective value:"):
            parts = line.strip().split(" ")
            return float(parts[2])
    return None


# --- Test Cases ---


def test_solve(test_env_small):
    """input small.mps, run solve with --blocks 2"""
    input_file = "small.mps"

    res = runner.invoke(app, ["solve", input_file, "-b", 2])
    assert res.exit_code == 0
    assert get_objective_value(res.stdout) == 3


def test_solve_w_dec(test_env_small):
    """input small.mps, run solve with --dec-file small.dec"""
    input_file = "small.mps"
    input_dec = "small.dec"

    res = runner.invoke(app, ["solve", input_file, "--dec-file", input_dec])
    assert res.exit_code == 0
    assert get_objective_value(res.stdout) == 3


def test_annotate_dec_split_solve(test_env_small):
    """input small.mps and small.dec and run annotate, split then solve."""
    input_file = "small.mps"
    dec_file = "small.dec"

    # 1. Annotate
    res1 = runner.invoke(app, ["annotate", str(input_file), "--dec-file", str(dec_file)])
    assert res1.exit_code == 0
    annotated_gdx, blocks = get_output_info(res1.stdout)

    # 2. Split
    res2 = runner.invoke(app, ["split", annotated_gdx, "-b", int(blocks)])
    assert res2.exit_code == 0

    # 3. Solve
    filestem = Path(annotated_gdx).stem
    res3 = runner.invoke(app, ["solve", filestem, "-b", int(blocks)])
    assert res3.exit_code == 0
    assert get_objective_value(res3.stdout) == 3


def test_annotate_blocks_split_solve(test_env_small):
    """input small.mps, run annotate with --blocks 2, split then solve"""
    input_file = "small.mps"

    res1 = runner.invoke(app, ["annotate", str(input_file), "--blocks", "2"])
    assert res1.exit_code == 0
    annotated_gdx, blocks = get_output_info(res1.stdout)

    res2 = runner.invoke(app, ["split", annotated_gdx, "-b", int(blocks)])
    assert res2.exit_code == 0

    filestem = Path(annotated_gdx).stem
    res3 = runner.invoke(app, ["solve", filestem, "-b", int(blocks)])
    assert res3.exit_code == 0
    assert get_objective_value(res3.stdout) == 3


def test_annotate_no_blocks_error(test_env_small):
    """input small.mps, run annotate without specifying blocks, split then solve. Expect Error."""
    input_file = "small.mps"

    res1 = runner.invoke(app, ["annotate", str(input_file)])

    # If annotate fails immediately without blocks, the test succeeds
    if res1.exit_code != 0:
        return

    annotated_gdx, blocks = get_output_info(res1.stdout)

    res2 = runner.invoke(app, ["split", str(annotated_gdx), "-b", int(blocks)])

    # If split fails because blocks wasn't parsed correctly, the test succeeds
    if res2.exit_code != 0:
        return

    filestem = Path(annotated_gdx).stem
    res3 = runner.invoke(app, ["solve", filestem, "-b", int(blocks)])

    # The process must have failed by the end of the pipeline
    assert res3.exit_code != 0, "Expected the pipeline to fail without --blocks, but it succeeded."


def test_indus_solve(test_env_indus):
    """input dump_annot_z_9b.gdx, then solve"""
    input_file = Path("dump_annot_z_9b.gdx")
    blocks = "9"  # Extracted implicitly based on file naming convention

    res = runner.invoke(app, ["solve", str(input_file), "-b", blocks])
    assert res.exit_code == 0
    assert get_objective_value(res.stdout) == 114874


def test_indus_solve_w_split(test_env_indus):
    """input dump_annot_z_9b.gdx, then solve with --split"""
    input_file = Path("dump_annot_z_9b.gdx")
    blocks = "9"  # Extracted implicitly based on file naming convention

    res = runner.invoke(app, ["solve", str(input_file), "--split", "-b", blocks])
    assert res.exit_code == 0
    assert get_objective_value(res.stdout) == 114874


def test_indus_split_solve(test_env_indus):
    """input dump_annot_z_9b.gdx, split then solve"""
    input_file = Path("dump_annot_z_9b.gdx")
    blocks = "9"  # Extracted implicitly based on file naming convention

    res1 = runner.invoke(app, ["split", str(input_file), "-b", blocks])
    assert res1.exit_code == 0

    filestem = input_file.stem
    res2 = runner.invoke(app, ["solve", filestem, "-b", blocks])
    assert res2.exit_code == 0
    assert get_objective_value(res2.stdout) == 114874
