
import cmd
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Optional

CONTROLLER_DIR="/home/maher/Documents/GAMS/Development/pips/pips-ipmpp/docker/develop"

class ControllerShell(cmd.Cmd):
    """
    An interactive shell for orchestrating PIPS-IPM++ workflows.
    """
    intro = 'Welcome to the PIPS-IPM++ interactive controller shell. '\
            'Type `help` or `?` to list commands, and `exit` or `quit` to leave.'
    prompt = '(pips-ipm) > '

    def __init__(self):
        super().__init__()
        # --- Session State ---
        self.input_file: Optional[Path] = None
        self.dec_file: Optional[Path] = None
        self.annotated_gdx: Optional[Path] = None
        self.n_scenarios: int = 0
        self.is_split: bool = False

    def _reset_state(self):
        """Resets all state variables to their initial values."""
        self.input_file = None
        self.dec_file = None
        self.annotated_gdx = None
        self.n_scenarios = 0
        self.is_split = False

    def _run_controller_command(self, args: list) -> Optional[str]:
        """Helper to run commands from controller.py as a subprocess."""
        cmd = [sys.executable, f"{CONTROLLER_DIR}/controller.py", *args]
        print(f"Executing: {' '.join(cmd)}")
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            # printing the stdout to provide feedback to the user
            if result.stdout:
               print(result.stdout, file=sys.stdout, end='')

            # Print stderr for real-time feedback from the controller's run_command
            if result.stderr:
                print(result.stderr, file=sys.stderr, end='')
            # Return the last line of stdout, which contains the result for 'annotate'
            return result.stdout.strip().split()[-1]
        except subprocess.CalledProcessError as e:
            print(f"Error executing command: {' '.join(cmd)}", file=sys.stderr)
            print(e.stdout, file=sys.stderr)
            print(e.stderr, file=sys.stderr)
            return None

    # --- Interactive Commands ---

    def do_read(self, line: str):
        """
        Reads one or more problem files into the session.
        Usage: read <primary_file.mps/gdx> [secondary_file.dec]
        """
        self._reset_state()
        try:
            args = shlex.split(line)
            if not args:
                print("Error: `read` requires at least one file path.", file=sys.stderr)
                return

            cwd = os.getcwd()
            for arg in args:
                p = Path(arg)
                prefix = '' if str(p).startswith('/') else f'{cwd}/'
                if not p.exists():
                    print(f"Error: File not found: {p}", file=sys.stderr)
                    return
                if p.suffix in (".mps", ".mps.gz", ".gdx"):
                    self.input_file = f'{prefix}{p}'
                elif p.suffix == ".dec":
                    self.dec_file = f'{prefix}{p}'

            if self.input_file:
                print(f"Successfully read input file: {self.input_file}")
                if self.dec_file:
                    print(f"Successfully read dec file: {self.dec_file}")
            else:
                print("Error: No valid primary input file (.mps, .gdx) provided.", file=sys.stderr)

        except Exception as e:
            print(f"An error occurred in read: {e}", file=sys.stderr)

    def do_annotate(self, line: str):
        """
        Annotates the currently loaded problem file.
        Usage (pipstools): annotate --pipstools-args="--method <...>"
        Usage (mps-dec):   annotate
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

        result_line = self._run_controller_command(cmd_args)

        if result_line:
            try:
                gdx_path_str, n_scenarios_str = result_line.split(',')
                self.annotated_gdx = Path(gdx_path_str)
                self.n_scenarios = int(n_scenarios_str)
                self.is_split = False # Reset split status
                print(f"Annotation successful. Output: {self.annotated_gdx}, Scenarios: {self.n_scenarios}")
            except (ValueError, IndexError):
                print(f"Error: Could not parse annotation result: {result_line}", file=sys.stderr)

    def do_split(self, line: str):
        """
        Splits the last annotated GDX file or a specified GDX file.
        Usage: split [--blocks <num>]
        """
        gdx_to_split = self.annotated_gdx or self.input_file
        if not gdx_to_split or gdx_to_split.suffix != ".gdx":
            print("Error: No valid .gdx file to split. Please 'read' or 'annotate' first.", file=sys.stderr)
            return

        blocks = self.n_scenarios
        try:
            # Allow overriding blocks if specified
            args = shlex.split(line)
            if "--blocks" in args:
                blocks = int(args[args.index("--blocks") + 1])
            elif "-b" in args:
                blocks = int(args[args.index("-b") + 1])
        except (ValueError, IndexError):
            print("Error: Invalid argument for --blocks.", file=sys.stderr)
            return
            
        if blocks == 0:
            print("Error: Number of blocks not set. Please annotate first or specify with --blocks.", file=sys.stderr)
            return
            
        cmd_args = ["split", str(gdx_to_split), "--blocks", str(blocks)]
        if self._run_controller_command(cmd_args) is not None:
             self.n_scenarios = blocks # Update scenario count if overridden
             self.is_split = True
             print("Split successful.")

    def do_solve(self, line: str):
        """
        Solves the currently loaded and split problem.
        Usage: solve [--gmspips-args="<...>"] [--mpi <num>] [--hsl-lib <path>]
        """
        if not self.is_split:
            print("Error: The instance must be split before solving.", file=sys.stderr)
            return
            
        source_gdx = self.annotated_gdx or self.input_file
        if not source_gdx:
             print("Error: No source GDX file is loaded.", file=sys.stderr)
             return

        filestem = source_gdx.name.replace(".gdx", "")
        
        cmd_args = ["solve", filestem, "--blocks", str(self.n_scenarios)]
        cmd_args.extend(shlex.split(line))
        
        self._run_controller_command(cmd_args)

    def do_exit(self, arg: str) -> bool:
        """Exits the interactive shell."""
        print('Exiting the controller shell. Goodbye!')
        return True
    
    def do_quit(self, arg: str) -> bool:
        """Alias for exit."""
        return self.do_exit(arg)

    def emptyline(self):
        """Do nothing on an empty line."""
        pass


if __name__ == '__main__':
    shell = ControllerShell()
    shell.cmdloop()
