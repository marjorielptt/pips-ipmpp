import cmd
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Optional

IN_DOCKER = os.getenv("IN_DOCKER", "False") == "True"

CONTROLLER_DIR = Path(__file__).parent

ALLOWED_EXTENSIONS = [".mps.gz", ".mps", ".lp.gz", ".lp", "gdx"]
ALLOWED_DEC_EXTENSIONS = [".dec"]
ALLOWED_SOL_EXTENSIONS = [".sol"]


class ControllerShell(cmd.Cmd):
    """
    An interactive shell for orchestrating PIPS-IPM++ workflows.
    """

    intro = (
        "Welcome to the PIPS-IPM++ interactive controller shell. "
        "Type `help` or `?` to list commands, and `exit` or `quit` to leave."
    )
    prompt = "(pips-ipm++) > "

    def __init__(self):
        super().__init__()
        self.commands = None

        # --- Session State ---
        self.input_file: Optional[Path] = None
        self.dec_file: Optional[Path] = None
        self.sol_file: Optional[Path] = None
        self.annotated_gdx: Optional[Path] = None
        self.solution_data: dict = {}
        self.num_blocks: int = 0
        self.is_split: bool = False

    def _reset_state(self):
        """Resets all state variables to their initial values."""
        self.input_file = None
        self.dec_file = None
        self.sol_file = None
        self.annotated_gdx = None
        self.solution_data = {}
        self.num_blocks = 0
        self.is_split = False

    def _run_controller_command(self, args: list) -> Optional[str]:
        """Helper to run commands from controller.py as a subprocess."""
        cmd = [sys.executable, f"{CONTROLLER_DIR}/controller.py", *args]

        if IN_DOCKER:
            cmd_str = " ".join(args)
        else:
            cmd_str = " ".join(cmd)

        print(f"Executing: {cmd_str}")
        try:
            process = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )

            last_line = None
            try:
                for line in process.stdout:
                    print(line, end="")
                    last_line = line.rstrip("\n")
            finally:
                process.wait()

            # Print stderr for real-time feedback from the controller's run_command
            if process.stderr:
                print(process.stderr, file=sys.stderr, end="")

            if process.returncode != 0:
                raise subprocess.CalledProcessError(returncode=process.returncode, cmd=process.args)

            # Return the last line of stdout, which contains the process for 'annotate'
            return last_line
        except subprocess.CalledProcessError as e:
            print(f"Error {e} executing command: {cmd_str}", file=sys.stderr)
            return None

    def _get_blocks_from_args(self, line: str):
        """return the number of blocks from the arguments, or the stored blocks"""
        success = True

        blocks = self.num_blocks
        blocks_in_args = False
        try:
            # Allow overriding blocks if specified
            args = shlex.split(line)
            if "--blocks" in args:
                blocks = int(args[args.index("--blocks") + 1])
                blocks_in_args = True
            elif "-b" in args:
                blocks = int(args[args.index("-b") + 1])
                blocks_in_args = True
        except (ValueError, IndexError):
            print("Error: Invalid argument for --blocks.", file=sys.stderr)
            success = False

        return blocks, blocks_in_args, success

    def _allowed_extension(self, suffix, extensions):
        suffixstr = str(suffix)
        for ext in extensions:
            if suffixstr.endswith(ext):
                return True

        return False

    def _parse_sol_file(self, filepath: str):
        """Parses a .sol file and stores the data in self.solution_data."""
        self.solution_data = {}
        try:
            with open(filepath, "r") as f:
                lines = f.readlines()

                if not lines:
                    return

                # Skip the first line (header) and parse the rest
                for line in lines[1:]:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        name = parts[0]
                        value = float(parts[1])
                        dual = float(parts[2])
                        self.solution_data[name] = {"value": value, "dual": dual}
        except Exception as e:
            print(f"Error parsing solution file {filepath}: {e}", file=sys.stderr)

    def _check_and_load_solution(self, last_line: Optional[str]):
        """Checks the final command output line for a generated .sol file and loads it."""
        if not last_line:
            return

        last_line = last_line.strip()

        if last_line.startswith("Solution written to"):
            # Extract the file path by splitting on the exact phrase
            sol_path = last_line.split("Solution written to")[1].strip()
            self.sol_file = Path(sol_path)
            self._parse_sol_file(sol_path)
            print(f"\n[Auto-loaded solution data from {self.sol_file}]")

    def get_commands(self):
        if self.commands is None:
            self.commands = sorted(name[3:] for name in self.get_names() if name.startswith("do_"))
        return self.commands

    # --- Interactive Commands ---

    def do_help(self, arg):
        """
        Displays the help text
        """
        # show specific help or full custom listing
        if arg:
            # fallback to existing per-command help
            try:
                h = getattr(self, "help_" + arg, None)
                if h:
                    return h()
                else:
                    doc = getattr(getattr(self, "do_" + arg), "__doc__")
                    print(doc)
                    return
            except AttributeError:
                print(f"No help for {arg}")
        else:
            shell_cmds = ["help", "help <command>", "exit", "quit", "EOF"]

            def print_help(cmd):
                # show short description from help_<cmd> or docstring
                h = getattr(self, "help_" + cmd, None)
                if h:
                    # capture printed help (or call directly)
                    h()
                else:
                    doc = getattr(getattr(self, "do_" + cmd), "__doc__", "")
                    desc = doc.strip().splitlines()[0].strip() if doc else ""
                    print(f"  {c:<15} {desc:<}")

            # custom formatted index
            cmds = [
                name[3:]
                for name in self.get_names()
                if name.startswith("do_") and name[3:] not in shell_cmds
            ]
            print("Controller commands:")
            for c in sorted(set(cmds)):
                print_help(c)

            print()
            print("Shell commands:")
            for c in shell_cmds:
                if c == "EOF":
                    continue
                if c == "help <command>":
                    print(f"  {c:<15} displays help for <command>")
                else:
                    print_help(c)

    def do_read(self, line: str):
        """
        Reads one or more problem files into the session.
        Usage: read <primary_file.{mps,lp,gdx}> [secondary_file.dec]
        """

        try:
            args = shlex.split(line)
            if not args:
                print("Error: `read` requires at least one file path.", file=sys.stderr)
                return

            input_file = None
            dec_file = None
            sol_file = None
            file_not_found = []

            cwd = os.getcwd()
            for arg in args:
                p = Path(arg)
                prefix = "" if str(p).startswith("/") else f"{cwd}/"
                # first checking if the file exists. It may not exist, because
                # the file stem could be provided. In such cases, we need to
                # check if the problem has already been split. Not a good
                # check, but we see if a GDX file for the first block is
                # present in the directory.
                if not p.exists():
                    # checking if the problem is just a filestem, i.e. there is
                    # no suffix
                    if p.suffix == "" and p.with_name(p.stem + "0.gdx").exists():
                        input_file = f"{prefix}{p}"

                        # we can set the problem as being split, because this
                        # is the only possible path with just a file stem
                        self.is_split = True
                    else:
                        file_not_found.append(p)
                        continue

                suffix = "".join(p.suffixes)
                if self._allowed_extension(suffix, ALLOWED_EXTENSIONS):
                    input_file = f"{prefix}{p}"
                elif self._allowed_extension(suffix, ALLOWED_DEC_EXTENSIONS):
                    dec_file = f"{prefix}{p}"
                elif self._allowed_extension(suffix, ALLOWED_SOL_EXTENSIONS):
                    sol_file = f"{prefix}{p}"

            # if an input file is read, then we reset the state.
            if input_file is not None:
                self._reset_state()
                self.input_file = input_file
                print(f"Successfully read input file: {self.input_file}")

            if dec_file is not None:
                self.dec_file = dec_file
                print(f"Successfully read dec file: {self.dec_file}")

            if sol_file is not None:
                self.sol_file = sol_file
                self._parse_sol_file(sol_file)
                print(f"Successfully read sol file: {self.sol_file}")

            # reporting errors that occurred during reading.
            for p in file_not_found:
                print(f"Error: File not found: {p}", file=sys.stderr)

            if input_file is None and dec_file is None and sol_file is None:
                print(
                    f"Error: No valid file ({', '.join(ALLOWED_EXTENSIONS + ALLOWED_DEC_EXTENSIONS)}) or file stem provided.",
                    file=sys.stderr,
                )

        except Exception as e:
            print(f"An error occurred in read: {e}", file=sys.stderr)

    def do_blocks(self, line: str):
        """
        Sets the number of blocks for annotation, splitting and solving.
        """
        args = shlex.split(line)
        if not args:
            print("Error: `blocks` requires the number of blocks to be set.", file=sys.stderr)
            return

        # the number of blocks is the first argument in the line.
        try:
            num_blocks = int(args[0])
        except Exception as e:
            print(f"Error {e}: {args[0]} is not a valid entry for blocks", file=sys.stderr)
            return

        if num_blocks <= 0:
            print(f"Error: incorrect number of blocks {num_blocks}. Must be >= 1", file=sys.stderr)
            return

        self.num_blocks = num_blocks

    def do_annotate(self, line: str):
        """
        Annotates the currently loaded problem file.
        If there is no DEC file loaded, then pipstools is called.

        NOTE: All arguments are passed to pipstools.
        """
        if not self.input_file:
            print("Error: No file loaded. Please use the 'read' command first.", file=sys.stderr)
            return

        cmd_args = ["annotate", str(self.input_file)]
        if self.dec_file:
            cmd_args.extend(["--dec-file", str(self.dec_file)])
        else:
            # Assume the line contains the pipstools args
            cmd_args.extend(shlex.split(line))

        # retrieving the number of blocks if it is set
        blocks, blocks_in_args, success = self._get_blocks_from_args(line)

        if not success:
            return

        if blocks > 0 and not blocks_in_args:
            cmd_args.extend(["--blocks", str(blocks)])

        result_line = self._run_controller_command(cmd_args)

        if result_line:
            try:
                line_list = result_line.split(" ")
                gdx_path_str = line_list[3]
                num_blocks_str = line_list[5]
                self.annotated_gdx = Path(gdx_path_str)
                self.num_blocks = int(num_blocks_str)
                self.is_split = False  # Reset split status
                print(
                    f"Annotation successful. Output: {self.annotated_gdx}, Blocks: {self.num_blocks}"
                )
            except (ValueError, IndexError):
                print(
                    "Annotation unsuccessful.\nTIP: Try using a different the number of blocks.",
                    file=sys.stderr,
                )

    def do_split(self, line: str):
        """
        Splits the last annotated GDX file or a specified GDX file.
        When specifying the number of blocks, this is cached.

        Arguments:
            --blocks <num>      (Optional) the number of blocks to split the problem into.

        NOTE: all other arguments are passed to the PIPS-IPM++ `split` command.

        Usage: split [--blocks <num>]
        """
        read_error = False
        try:
            gdx_to_split = self.annotated_gdx or Path(self.input_file)
        except Exception:
            read_error = True

        if read_error or not gdx_to_split or gdx_to_split.suffix != ".gdx":
            print(
                "Error: No valid .gdx file to split. Please 'read' or 'annotate' first.",
                file=sys.stderr,
            )
            return

        blocks, blocks_in_args, success = self._get_blocks_from_args(line)

        if not success:
            return

        cmd_args = ["split", str(gdx_to_split)]

        # Only pass --blocks if the user explicitly provided it or it was stored
        if blocks > 0:
            cmd_args.extend(["--blocks", str(blocks)])

        last_line = self._run_controller_command(cmd_args)

        if last_line is not None and not last_line.startswith("Error"):
            self.is_split = True
            print("Split successful.")

            if blocks > 0:
                self.num_blocks = blocks  # Update block count if overridden or preset
                print(f"\nThe number of blocks <{blocks}> will be stored.")
            else:
                # Extract the deduced block count from the final execution string
                match = re.search(r"--blocks\s+(\d+)", last_line)
                if match:
                    self.num_blocks = int(match.group(1))
                    print(f"\nDeduced number of blocks <{self.num_blocks}> has been stored.")
                else:
                    print(
                        "\nWarning: Could not extract deduced block count from output. Please specify --blocks during solvesplit."
                    )
        else:
            print("Split unsuccessful")

    def solvesplit(self, line: str):
        """
        Solves the currently loaded and split problem.
        The arguments are:
            --blocks <num>      the number of blocks in the problem.
            --mpi <num>         the number of MPI processes to use. This should
                                be less than or equal the number of blocks.
            --hsl-lib <path>    the path to the HSL libraries.

        NOTE: all other arguments will be passed to the PIPS-IPM++ `solvesplit` command.

        Usage: solvesplit [--blocks <num>] [--mpi <num>] [--hsl-lib <path>]
        """
        read_error = False
        try:
            source_gdx = self.annotated_gdx or Path(self.input_file)
        except Exception:
            read_error = True

        if read_error or not source_gdx:
            print("Error: No source GDX file or filestem is loaded.", file=sys.stderr)
            return

        # retrieving the blocks from the store or from the arguments.
        blocks, blocks_in_args, success = self._get_blocks_from_args(line)

        if not success:
            return

        # the blocks must either be set when annotating/splitting or as input
        # to the solvesplit command
        if blocks <= 0:
            print("Error: the number of blocks must be set to solve the GDX file")
            return

        filestem = source_gdx.with_name(source_gdx.name.replace(".gdx", ""))

        # checking if the split files exist.
        for b in range(blocks):
            block_gdx = filestem.with_name(f"{filestem.name}{b}.gdx")
            if not block_gdx.exists():
                print("Error: the source file has not been split successfully.")
                return

        cmd_args = ["solvesplit", str(filestem)]
        if not blocks_in_args:
            cmd_args.extend(["--blocks", str(blocks)])
        cmd_args.extend(shlex.split(line))

        last_line = self._run_controller_command(cmd_args)
        self._check_and_load_solution(last_line)

    def do_solve(self, line: str):
        """
        Solves the stored instance using PIPS-IPM++ by performing annotation, splitting then solving.
        If the instance is an MPS, then a DEC file is required for block annotation.
        Instances in GDX format can either be annotated, split then solved; split
        then solved; or directly solved.
        Finally, an instance provided as a file stem will be solved.

        Arguments:
            --blocks <num>             the number of blocks.
            --annotate                 force annotate step for GDX inputs.
            --split                    force split step for GDX inputs.
            --annotation-args "<args>" arguments to pass to pipstools for annotation.
            --mpi <num>                number of MPI processes to use.
            --hsl-lib <path>           path to the HSL libraries.

        NOTE: all other arguments will be passed to the PIPS-IPM++ `gmspips` executable.

        Usage: solve [--blocks <num>] [--annotate] [--split] [--annotation-args "<args>"] [--mpi <num>] [--hsl-lib <path>]
        """
        read_error = False
        try:
            source_gdx = self.annotated_gdx or Path(self.input_file)
        except Exception:
            read_error = True

        if read_error or not source_gdx:
            print("Error: No source GDX file or filestem is loaded.", file=sys.stderr)
            return

        if self.is_split:
            source_gdx = source_gdx.with_name(source_gdx.name.replace(".gdx", ""))

        cmd_args = ["solve", str(source_gdx)]
        user_args = shlex.split(line)

        # Inject dec file if loaded and not explicitly provided by the user
        if self.dec_file and "--dec-file" not in user_args:
            cmd_args.extend(["--dec-file", str(self.dec_file)])

        # Inject blocks if known and not explicitly provided by the user
        if self.num_blocks > 0 and not ("--blocks" in user_args or "-b" in user_args):
            cmd_args.extend(["--blocks", str(self.num_blocks)])

        cmd_args.extend(user_args)

        last_line = self._run_controller_command(cmd_args)
        self._check_and_load_solution(last_line)

    def do_solution(self, line: str):
        """
        Prints the loaded solution data.

        Usage:
            solution                       (prints the full solution: value and dual)
            solution value                 (prints the solution values for all variables and constraints)
            solution dual                  (prints the dual values for all variables and constraints)
            solution x1 x2 e1              (prints value and dual for specific variables and/or constraints)
            solution value x1 x2 e1        (prints only the value for specific variables and/or constraints)
            solution dual x1 x2 e1         (prints only the dual for specific variables and/or constraints)
        """
        if not self.solution_data:
            print(
                "Error: No solution data loaded. Please 'read' a .sol file first.", file=sys.stderr
            )
            return

        args = shlex.split(line)

        # Determine print mode and solution elements to look up
        if not args:
            print_mode = "both"
            elems_to_print = list(self.solution_data.keys())
        else:
            # Check the first argument strictly for the modifiers
            first_arg = args[0].lower()
            if first_arg == "value":
                print_mode = "value"
                elems_to_print = args[1:]
            elif first_arg == "dual":
                print_mode = "dual"
                elems_to_print = args[1:]
            else:
                print_mode = "both"
                elems_to_print = args

            # If the user typed 'solution value' or 'solution dual' with no solution elements,
            # we default to printing that specific property for all solution elements.
            if not elems_to_print:
                elems_to_print = list(self.solution_data.keys())

        # Print table headers
        if print_mode == "both":
            print(f"{'Name':<15} {'Value':<25} {'Dual':<25}")
            print("-" * 65)
        elif print_mode == "value":
            print(f"{'Name':<15} {'Value':<25}")
            print("-" * 41)
        elif print_mode == "dual":
            print(f"{'Name':<15} {'Dual':<25}")
            print("-" * 41)

        # Print the requested solution elements
        for elem in elems_to_print:
            if elem not in self.solution_data:
                # Provide a clear missing indicator that aligns with the columns
                if print_mode == "both":
                    print(f"{elem:<15} {'-- Not found --':<25} {'-- Not found --':<25}")
                else:
                    print(f"{elem:<15} {'-- Not found --':<25}")
                continue

            val = self.solution_data[elem]["value"]
            dual = self.solution_data[elem]["dual"]

            if print_mode == "both":
                print(f"{elem:<15} {val:<25} {dual:<25}")
            elif print_mode == "value":
                print(f"{elem:<15} {val:<25}")
            elif print_mode == "dual":
                print(f"{elem:<15} {dual:<25}")

    def do_exit(self, arg: str) -> bool:
        """Exits the interactive shell."""
        print("Exiting the controller shell. Goodbye!")
        return True

    def do_quit(self, arg: str) -> bool:
        """Alias for exit."""
        return self.do_exit(arg)

    def do_EOF(self, line):
        print()
        return True

    def emptyline(self):
        """Do nothing on an empty line."""
        pass

    def expand_prefix(self, word):
        cmds = self.get_commands()
        matches = [c for c in cmds if c.startswith(word)]
        if len(matches) >= 1:
            return matches
        return None  # ambiguous or no match

    def precmd(self, line):
        """
        this allows for partial inputs to be used
        """
        line = line.strip()
        if not line:
            return line

        parts = line.split(None, 1)
        cmd_word = parts[0]
        matches = self.expand_prefix(cmd_word)

        if matches:
            if len(matches) == 1:
                parts[0] = matches[0]
                return " ".join(parts)
            else:  # there are multiple matches
                print(f"Ambiguous command {parts[0]}. Matches: {', '.join(matches)}")
                return ""

        return line  # leave as-is (will result in unknown command or exact match)


if __name__ == "__main__":
    shell = ControllerShell()
    shell.cmdloop()
