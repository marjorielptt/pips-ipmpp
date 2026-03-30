
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Callable

import typer
from typing_extensions import Annotated

app = typer.Typer(
    name="controller",
    add_completion=False,
    help="A script for annotating, splitting, and solving optimization problems with PIPS-IPM++.",
    no_args_is_help=True,
)

IN_DOCKER = (os.getenv("IN_DOCKER", "False") == "True")

# --- Constants & Config ---
PIPS_DIR = Path("/pips-ipmpp/build")
GMSCHK_EXE = PIPS_DIR / "gmschk"
GMSPIPS_EXE = PIPS_DIR / "gmspips"
MPS2JAC_GMS = Path(__file__).parent.parent / "mps2jac.gms"

class Config:
    def __init__(self):
        self._gams_dir = None
    @property
    def gams_dir(self) -> Path:
        if self._gams_dir is None:
            self._gams_dir = self._get_gams_dir()
        return self._gams_dir
    def _get_gams_dir(self) -> Path:
        try:
            result = subprocess.run(
                ["gamspy", "show", "base"], capture_output=True, text=True, check=True, encoding="utf-8"
            )
            return Path(result.stdout.strip())
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            typer.secho(f"Error: {e}", fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from e

config = Config()

# --- Utility Functions ---
def run_command(cmd: List[str], env: Optional[dict] = None, output_handler:
                Optional[Callable[[str], None]] = None, data = None) -> None:
    typer.secho(f"Executing: {' '.join(cmd)}", err=True)
    process = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, env=env, encoding="utf-8"
    )
    if process.stdout:
        for line in iter(process.stdout.readline, ""):
            if output_handler:
                output_handler(line, data)
            else:
                typer.echo(line, nl=False)
    process.wait()
    if process.returncode != 0:
        typer.secho(f"Command failed with exit code {process.returncode}", fg=typer.colors.RED, err=True)
        raise typer.Exit(process.returncode)

def get_n_blocks_from_dec(dec_file: Path) -> int:
    try:
        with open(dec_file, "r", encoding="utf-8") as f:
            found_marker = False
            for line in f:
                if found_marker:
                    return int(line.strip())
                if line.strip().upper() == "NBLOCKS":
                    found_marker = True
        raise ValueError("'NBLOCKS' marker not found")
    except (IOError, ValueError) as e:
        typer.secho(f"Error reading blocks from {dec_file}: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e

# --- CLI Commands ---
@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def annotate(
    ctx: typer.Context,
    input_file: Annotated[Path, typer.Argument(exists=True, help="Input file (.mps or .gdx).")] = None,
    dec_file: Annotated[Optional[Path], typer.Option(exists=True, help="Path to .dec file for MPS+DEC workflow.")] = None,
):
    """
    Annotates a problem and prints the output GDX file path and scenario count.
    If --dec-file is not used, all extra arguments are passed to pipstools 'annotate'.
    For more information about the pipstools 'annotate' function,
    run 'pipstools annotate --help'
    """

    def get_annotated_gdx(in_file, n_blocks = None):
        suffix = f'{n_blocks}b' if n_blocks is not None else 'annot'
        return Path(f'{in_file.stem}_{suffix}.gdx')

    if not input_file:
        typer.secho("Error: Missing argument 'INPUT_FILE'.", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)

    if dec_file:
        if ctx.args:
            typer.secho("Warning: Extra arguments are ignored when --dec-file is used.", fg=typer.colors.YELLOW, err=True)
        if input_file.suffix not in [".mps", ".mps.gz"]:
            typer.secho("Error: --dec-file requires an .mps or .mps.gz input file.", fg=typer.colors.RED, err=True)
            raise typer.Exit(1)

        n_blocks = get_n_blocks_from_dec(dec_file)
        mps2gms_exe = config.gams_dir / "mps2gms"
        gams_exe = config.gams_dir / "gams"
        temp_gdx = Path("mps2gms_with_dec.gdx")
        annotated_gdx = get_annotated_gdx(input_file, n_blocks)

        try:
            run_command([str(mps2gms_exe), str(input_file), f"DEC={dec_file}",
                         f"GDX={temp_gdx}", "GMS=", "PY="])
            run_command([str(gams_exe), str(MPS2JAC_GMS),
                         f"--input_gdx={temp_gdx}",
                         f"--output_gdx={str(annotated_gdx)[:-4]}",
                         "o=/dev/null"]
                        )
            typer.echo(f"{annotated_gdx},{n_blocks}")
        finally:
            for f in [temp_gdx, Path("isEmpty.gms")]:
                f.unlink(missing_ok=True)

    else:
        callback_data = [None]
        def split_output_handler(line: str, data):
            typer.echo(line, nl=False)
            if line.strip().startswith("Wrote file"):
                data[0] = line.strip().split()[2]

        pipstools_args = ctx.args
        cmd = ["pipstools", "annotate", str(input_file), *pipstools_args]

        blocks = None
        for i, arg in enumerate(pipstools_args):
            if arg in ("--blocks", "-b"):
                blocks = int(pipstools_args[i+1])
                break

        run_command(cmd, output_handler=split_output_handler, data=callback_data)
        final_file = callback_data[0]
        n_blocks = 0
        match = re.search(r'_(\d+)b', final_file)
        if match:
            n_blocks = match.group(1)

        typer.echo(f"{final_file},{n_blocks}")

@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def split(
    ctx: typer.Context,
    gdx_file: Annotated[Path, typer.Argument(exists=True, help="Annotated GDX file to split.")],
    blocks: Annotated[int, typer.Option("-b", "--blocks", help="Number of blocks.")],
):
    """
    Splits an annotated GDX file using gmschk.
    All extra arguments are passed to gmschk.
    """
    gmschk_args = ctx.args

    def split_output_handler(line: str, data):
        if line.strip().startswith("gmspipscall:"):
            filestem = gdx_file.stem
            line_parts = line.strip().split()
            extra_args_exist = False
            if filestem in line_parts:
                filestem_index = line_parts.index(filestem)
                extra_args_exist = filestem_index < len(line_parts) - 1

            if IN_DOCKER:
               new_line = "cli"
            else:
               new_line = "python controller.py"

            new_line += f" solve -b {blocks} {filestem}"

            if extra_args_exist:
                new_line += " ..."

            new_line += "\n"

            typer.echo(new_line, nl=False)
        else:
            typer.echo(line, nl=False)

    run_command(
        [str(GMSCHK_EXE), "-T", str(blocks), *gmschk_args, str(gdx_file)],
        output_handler=split_output_handler,
    )


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def solve(
    ctx: typer.Context,
    filestem: Annotated[str, typer.Argument(help="Filestem of the split GDX files.")],
    blocks: Annotated[int, typer.Option("-b", "--blocks", help="Number of blocks.")],
    mpi: Annotated[Optional[int], typer.Option(help="Number of processors for MPI execution.")] = None,
    hsl_lib: Annotated[Optional[Path], typer.Option(exists=True, help="Path to HSL library directory.")] = None,
):
    """
    Solves a split problem using gmspips.
    All extra arguments are passed to gmspips.
    """
    total_procs = blocks
    gmspips_args = ctx.args
    env = os.environ.copy()
    if hsl_lib:
        env["LD_LIBRARY_PATH"] = f"{env.get('LD_LIBRARY_PATH', '')}:{hsl_lib.resolve()}"

    cmd = []
    if mpi:
        if mpi < 2:
            typer.secho("Warning: --mpi should be >= 2 for parallel execution.", fg=typer.colors.YELLOW, err=True)
        cmd.extend(["mpirun", "-n", str(mpi)])

    cmd.append(str(GMSPIPS_EXE))
    cmd.extend([str(total_procs), *gmspips_args, filestem])
    run_command(cmd, env=env)

if __name__ == "__main__":
    app()
