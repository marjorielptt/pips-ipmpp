
import cmd
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Optional

IN_DOCKER = (os.getenv("IN_DOCKER", "False") == "True")

CONTROLLER_DIR = Path(__file__).parent

class ControllerShell(cmd.Cmd):
    """
    An interactive shell for orchestrating PIPS-IPM++ workflows.
    """
    intro = 'Welcome to the PIPS-IPM++ interactive controller shell. '\
            'Type `help` or `?` to list commands, and `exit` or `quit` to leave.'
    prompt = '(pips-ipm) > '

    def __init__(self):
        super().__init__()
        self.commands = None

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

        if IN_DOCKER:
            cmd_str = ' '.join(args)
        else:
            cmd_str = ' '.join(cmd)

        print(f"Executing: {cmd_str}")
        try:
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)

            last_line = None
            try:
                for line in process.stdout:
                    print(line, end='')
                    last_line = line.rstrip('\n')
            finally:
                process.wait()

            # Print stderr for real-time feedback from the controller's run_command
            if process.stderr:
                print(process.stderr, file=sys.stderr, end='')

            if process.returncode != 0:
               raise subprocess.CalledProcessError(
                     returncode=process.returncode,
                     cmd = process.args)

            # Return the last line of stdout, which contains the process for 'annotate'
            return last_line
        except subprocess.CalledProcessError as e:
            print(f"Error executing command: {cmd_str}", file=sys.stderr)
            return None


    def get_commands(self):
        if self.commands is None:
            self.commands = sorted(name[3:] for name in self.get_names() if name.startswith('do_'))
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
                h = getattr(self, 'help_' + arg, None)
                if h:
                    return h()
                else:
                    doc = getattr(getattr(self, 'do_' + arg), '__doc__')
                    print(doc)
                    return
            except AttributeError:
                print(f"No help for {arg}")
        else:
            shell_cmds = ['help', 'exit', 'quit', 'EOF']

            def print_help(cmd):
                # show short description from help_<cmd> or docstring
                h = getattr(self, 'help_' + cmd, None)
                if h:
                    # capture printed help (or call directly)
                    h()
                else:
                    doc = getattr(getattr(self, 'do_' + cmd), '__doc__', '')
                    desc = doc.strip().splitlines()[0].strip() if doc else ''
                    print(f"  {c:<10} {desc:<}")


            # custom formatted index
            cmds = [name[3:] for name in self.get_names() \
                    if name.startswith('do_') and name[3:] not in shell_cmds]
            print("Controller commands:")
            for c in sorted(set(cmds)):
                print_help(c)

            print()
            print("Shell commands:")
            for c in shell_cmds:
                if c == 'EOF':
                    continue
                print_help(c)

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
                # first checking if the file exists. It may not exist, because
                # the file stem could be provided. In such cases, we need to
                # check if the problem has already been split. Not a good
                # check, but we see if a GDX file for the first block is
                # present in the directory.
                if not p.exists():
                    # checking if the problem is just a filestem, i.e. there is
                    # no suffix
                    if p.suffix == "" and p.with_name(p.stem + '0.gdx').exists():
                        self.input_file = f'{prefix}{p}'

                        # we can set the problem as being split, because this
                        # is the only possible path with just a file stem
                        self.is_split = True
                    else:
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
        gdx_to_split = self.annotated_gdx or Path(self.input_file)
        if not gdx_to_split or gdx_to_split.suffix != ".gdx":
            print("Error: No valid .gdx file to split. Please 'read' or 'annotate' first.", file=sys.stderr)
            return

        blocks = self.n_scenarios + 1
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
            return

        if blocks == 0:
            print("Error: Number of blocks not set. Please annotate first or specify with --blocks.", file=sys.stderr)
            return

        cmd_args = ["split", str(gdx_to_split), "--blocks", str(blocks)]
        if self._run_controller_command(cmd_args) is not None:
            if blocks_in_args:
               self.n_scenarios = blocks - 1 # Update scenario count if overridden
            self.is_split = True
            print("Split successful.")
        else:
            print("Split unsuccessful")

    def do_solve(self, line: str):
        """
        Solves the currently loaded and split problem.
        Usage: solve [--gmspips-args="<...>"] [--blocks <num>] [--mpi <num>] [--hsl-lib <path>]
        """
        source_gdx = self.annotated_gdx or Path(self.input_file)
        if not source_gdx:
             print("Error: No source GDX file or filestem is loaded.", file=sys.stderr)
             return

        blocks = self.n_scenarios + 1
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
            return

        # the blocks must either be set when annotating/splitting or as input
        # to the solve command
        if blocks == 0:
            print("Error: the number of blocks must be set to solve the GDX file")
            return

        filestem = source_gdx.with_name(source_gdx.name.replace(".gdx", ""))

        # checking if the split files exist.
        for b in range(blocks):
            block_gdx = filestem.with_name(f"{filestem.name}{b}.gdx")
            if not block_gdx.exists():
                print("Error: the source file has not been split successfully.")
                return

        cmd_args = ["solve", str(filestem)]
        if not blocks_in_args:
            cmd_args.extend(["--blocks", str(blocks)])
        cmd_args.extend(shlex.split(line))

        self._run_controller_command(cmd_args)

    def do_exit(self, arg: str) -> bool:
        """Exits the interactive shell."""
        print('Exiting the controller shell. Goodbye!')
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
            else: # there are multiple matches
                print(f"Ambiguous command {parts[0]}. Matches: {', '.join(matches)}")
                return ""

        return line  # leave as-is (will result in unknown command or exact match)



if __name__ == '__main__':
    shell = ControllerShell()
    shell.cmdloop()
