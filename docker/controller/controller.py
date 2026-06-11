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

IN_DOCKER = os.getenv("IN_DOCKER", "False") == "True"

# --- Constants & Config ---

if IN_DOCKER:
    CONTROLLER_DIR = Path("/controller")
    PIPS_DIR = Path("/usr/local/bin")
else:
    CONTROLLER_DIR = Path(__file__).parent
    PIPS_DIR = CONTROLLER_DIR / "../../debug/"

GMSCHK_EXE = PIPS_DIR / "gmschk"
GMSPIPS_EXE = PIPS_DIR / "gmspips"

MPS2JAC_GMS = CONTROLLER_DIR.parent / "mps2jac.gms"

ALLOWED_EXTENSIONS = [".mps.gz", ".mps", ".lp.gz", ".lp"]
ALLOWED_GDX_EXTENSION = [".gdx"]
ALLOWED_DEC_EXTENSIONS = [".dec"]


def allowed_extension(suffix, extensions):
    suffixstr = str(suffix)
    for ext in extensions:
        if suffixstr.endswith(ext):
            return True

    return False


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
                ["gamspy", "show", "base"],
                capture_output=True,
                text=True,
                check=True,
                encoding="utf-8",
            )
            return Path(result.stdout.strip())
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            typer.secho(f"Error: {e}", fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from e


config = Config()


# --- Utility Functions ---
def run_command(
    cmd: List[str],
    env: Optional[dict] = None,
    output_handler: Optional[Callable[[str], None]] = None,
    data=None,
) -> None:
    typer.secho(f"Executing: {' '.join(cmd)}", err=True)
    process = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, encoding="utf-8"
    )
    if process.stdout:
        for line in iter(process.stdout.readline, ""):
            if output_handler:
                output_handler(line, data)
            else:
                typer.echo(line, nl=False)
    process.wait()
    if process.returncode != 0:
        typer.secho(
            f"Command failed with exit code {process.returncode}", fg=typer.colors.RED, err=True
        )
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


def get_annotated_gdx(in_file, n_blocks=None):
    stem = in_file
    while stem.suffix != "":
        stem = stem.with_suffix("")

    suffix = f"{n_blocks}b" if n_blocks is not None else "annot"
    return Path(f"{stem}_{suffix}.gdx")


# --- CLI Commands ---
@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def annotate(
    ctx: typer.Context,
    input_file: Annotated[
        Path, typer.Argument(exists=True, help="Input file (.mps or .gdx).")
    ] = None,
    dec_file: Annotated[
        Optional[Path], typer.Option(exists=True, help="Path to .dec file for MPS+DEC workflow.")
    ] = None,
):
    """
    Annotates a problem and prints the output GDX file path and block count.
    If --dec-file is not used, all extra arguments are passed to pipstools 'annotate'.
    For more information about the pipstools 'annotate' function,
    run 'pipstools annotate --help'
    """
    success = True

    if not input_file:
        typer.secho("Error: Missing argument 'INPUT_FILE'.", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)

    annotated_file = None
    annotated_blocks = None
    if dec_file:
        if ctx.args:
            typer.secho(
                "Warning: Extra arguments are ignored when --dec-file is used.",
                fg=typer.colors.YELLOW,
                err=True,
            )

        suffix = "".join(input_file.suffixes)
        if not allowed_extension(suffix, ALLOWED_EXTENSIONS):
            typer.secho(
                "Error: --dec-file expects an .mps{.gz} or .lp{.gz} input file.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(1)

        n_blocks = get_n_blocks_from_dec(dec_file)
        mps2gms_exe = config.gams_dir / "mps2gms"
        gams_exe = config.gams_dir / "gams"
        temp_gdx = Path("mps2gms_with_dec.gdx")
        annotated_gdx = get_annotated_gdx(input_file, n_blocks)

        try:
            run_command(
                [
                    str(mps2gms_exe),
                    str(input_file),
                    f"DEC={dec_file}",
                    f"GDX={temp_gdx}",
                    "GMS=",
                    "PY=",
                ]
            )
            run_command(
                [
                    str(gams_exe),
                    str(MPS2JAC_GMS),
                    f"--input_gdx={temp_gdx}",
                    f"--output_gdx={str(annotated_gdx)[:-4]}",
                    "o=/dev/null",
                ]
            )
            annotated_file = annotated_gdx
            annotated_blocks = n_blocks
        except:
            print("Error: failed annotation using DEC file.")
            success = False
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
                blocks = int(pipstools_args[i + 1])
                break

        try:
            run_command(cmd, output_handler=split_output_handler, data=callback_data)
            final_file = callback_data[0]
            n_blocks = 0
            match = re.search(r"_(\d+)b", final_file)
            if match:
                n_blocks = match.group(1)

            annotated_file = final_file
            annotated_blocks = n_blocks
        except:
            print("Error: failed annotation using pipstools")
            success = False

    if annotated_file is not None and annotated_blocks is not None:
        typer.echo(f"Annotated GDX file: {annotated_file} with {annotated_blocks} blocks")

    return success, annotated_file, annotated_blocks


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
    success = True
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

            new_line += f" solve --blocks {blocks} {filestem}"

            if extra_args_exist:
                new_line += " ..."

            new_line += "\n"

            typer.echo(new_line, nl=False)
        else:
            typer.echo(line, nl=False)

    try:
        run_command(
            [str(GMSCHK_EXE), "-T", str(blocks + 1), *gmschk_args, str(gdx_file)],
            output_handler=split_output_handler,
        )
    except:
        print(f"Error: failed splitting of {gdx_file}.")
        success = False

    return success


@app.command(
    name="execsolve",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    hidden=True,
)
def execsolve(
    ctx: typer.Context,
    filestem: Annotated[str, typer.Argument(help="Filestem of the split GDX files.")],
    blocks: Annotated[int, typer.Option("-b", "--blocks", help="Number of blocks.")],
    mpi: Annotated[
        Optional[int], typer.Option(help="Number of processors for MPI execution.")
    ] = None,
    hsl_lib: Annotated[
        Optional[Path], typer.Option(exists=True, help="Path to HSL library directory.")
    ] = None,
):
    """
    Solves a split problem using gmspips.
    All extra arguments are passed to gmspips.
    """
    gmspips_args = ctx.args
    env = os.environ.copy()
    if hsl_lib:
        env["LD_LIBRARY_PATH"] = f"{env.get('LD_LIBRARY_PATH', '')}:{hsl_lib.resolve()}"

    cmd = []
    if mpi:
        if mpi < 2:
            typer.secho(
                "Warning: --mpi should be >= 2 for parallel execution.",
                fg=typer.colors.YELLOW,
                err=True,
            )
        cmd.extend(["mpirun"])
        if IN_DOCKER:
            cmd.extend(["--allow-run-as-root"])
        cmd.extend(["-n", str(mpi)])

    cmd.append(str(GMSPIPS_EXE))
    cmd.extend([str(blocks + 1), filestem, "writesol", *gmspips_args])
    run_command(cmd, env=env)


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def solve(
    ctx: typer.Context,
    input_target: Annotated[
        str, typer.Argument(help="Input file (.mps, .mps.gz, .lp, .lp.gz, .gdx) or filestem.")
    ],
    blocks: Annotated[
        Optional[int], typer.Option("-b", "--blocks", help="Number of blocks.")
    ] = None,
    dec_file: Annotated[
        Optional[Path], typer.Option(exists=True, help="Path to .dec file for MPS+DEC workflow.")
    ] = None,
    do_annotate: Annotated[
        bool, typer.Option("--annotate", help="Force annotate step for GDX inputs.")
    ] = False,
    do_split: Annotated[
        bool, typer.Option("--split", help="Force split step for GDX inputs.")
    ] = False,
    annotation_args: Annotated[
        Optional[str],
        typer.Option("--annotation-args", help="Arguments to pass to pipstools for annotation."),
    ] = None,
    mpi: Annotated[
        Optional[int], typer.Option(help="Number of processors for MPI execution.")
    ] = None,
    hsl_lib: Annotated[
        Optional[Path], typer.Option(exists=True, help="Path to HSL library directory.")
    ] = None,
):
    """
    Solves the supplied instance using PIPS-IPM++ by performing annotation, splitting then solving.
    If the instance is an MPS, then a DEC file is required for block annotation.
    Instances in GDX format can either be annotated, split then solved; split
    then solved; or directly solved.
    Finally, an instance provided as a file stem will be solved.

    Arguments for annotations using pipstools are passed using the
    "--annontation-args" parameter.

    Extra arguments are forwarded to gmspips during the solve phase.
    """

    # helper method for cleaning up all gdx and map files that are created
    def cleanup(cleanup_files):
        for f in cleanup_files:
            p = Path(f)
            if p.suffix in (".gdx", ".map"):
                p.unlink(missing_ok=True)

    input_path = Path(input_target)
    suffixes = input_path.suffixes
    suffix = "".join(suffixes)

    run_annotate = False
    run_split = False
    is_filestem = False

    cleanup_files = []

    try:
        # 1. Determine workflow based on input type
        if allowed_extension(suffix, ALLOWED_EXTENSIONS):
            run_annotate = True
            run_split = True
        elif allowed_extension(suffix, ALLOWED_GDX_EXTENSION):
            if do_annotate:
                run_annotate = True
                run_split = True
            elif do_split:
                run_split = True
        else:
            is_filestem = True

        target_file = input_path
        current_blocks = blocks
        original_args = ctx.args.copy()  # Save extra args meant for gmspips

        # 2. Annotate step
        if run_annotate:
            if dec_file:
                current_blocks = get_n_blocks_from_dec(dec_file)
                ctx.args = []  # Clear args so inner commands ignore gmspips args
            else:
                # parsing the pipstools args
                pipstools_args = shlex.split(annotation_args) if annotation_args else []
                # if the blocks are set, these are added to the annotation args
                # If pipstools is used (no dec_file), pass blocks via context args if provided
                if current_blocks:
                    pipstools_args.extend(["--blocks", str(current_blocks)])
                ctx.args = pipstools_args

            typer.secho(f"\n--- Executing Annotate ---", fg=typer.colors.CYAN)
            success, target_file, current_blocks = annotate(
                ctx, input_file=target_file, dec_file=dec_file
            )

            # if the target_file is different from the input file, then we remove
            # this after the solve
            if Path(target_file) != input_path:
                cleanup_files.append(target_file)

            if not success:
                cleanup(cleanup_files)
                return

        # the annotate call will return a string for the target_file. This is
        # changed back to a Path
        target_file = Path(target_file)

        # 3. Split step
        if run_split:
            if not current_blocks:
                typer.secho(
                    "Error: Number of blocks must be provided (-b) or deduced to run split.",
                    fg=typer.colors.RED,
                    err=True,
                )
                raise typer.Exit(1)

            ctx.args = []  # Clear args so gmschk ignores gmspips args
            typer.secho(f"\n--- Executing Split ---", fg=typer.colors.CYAN)
            success = split(ctx, gdx_file=target_file, blocks=int(current_blocks))

            for i in range(int(current_blocks) + 1):
                cleanup_files.append(target_file.with_name(f"{target_file.stem}{i}.gdx"))
            cleanup_files.append(target_file.with_suffix(".map"))

            if not success:
                cleanup(cleanup_files)
                return

            target_file = target_file.with_suffix("")  # gmschk outputs are referenced by their stem

        # 4. Solvesplit step
        if is_filestem:
            target_file = Path(input_target)

        if not current_blocks:
            typer.secho(
                "Error: Number of blocks missing for solve step. Please provide -b/--blocks.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(1)

        ctx.args = original_args  # Restore extra args to pass to gmspips
        typer.secho(f"\n--- Executing Solve ---", fg=typer.colors.CYAN)
        success = execsolve(
            ctx, filestem=str(target_file), blocks=int(current_blocks), mpi=mpi, hsl_lib=hsl_lib
        )

    finally:
        cleanup(cleanup_files)


if __name__ == "__main__":
    app()
