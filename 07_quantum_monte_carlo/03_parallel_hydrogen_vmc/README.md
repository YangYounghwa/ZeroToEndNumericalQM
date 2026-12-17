# Parallel hydrogen VMC

Can four workers reduce the time to a given precision? Can four copies of
one trajectory make a bad result look precise? Answer both questions with
the same hydrogen atom you studied in [Chapter 2](../02_hydrogen_vmc/README.md).

The default experiment uses four independent Metropolis chains. Each chain
represents one electron moving around a fixed proton. The number of electrons
in the physical system stays at one.

## Start here

1. Read [theory](theory.md). Predict the energy and mean radius at α = 0.7.
2. Read the [numerical method](numerical_method.md). Predict what happens to
   the mean and its estimated error when you copy one chain four times.
3. Follow the [coding hints](coding_hints.md). Complete the PyTorch starter.
4. Check your file. Implement the NumPy worker pool. Check that file too.
5. Run the timing study. Record your own results before opening the
   [reference report](VALIDATION.md).
6. Try the MPI exercise if a runtime is available.

## Work on your own implementation

Use PowerShell from the repository root. Run this setup once. It stops if
the target directory already exists. Keep any work you have there.

```powershell
$chapter = '07_quantum_monte_carlo/03_parallel_hydrogen_vmc'
$work = 'workbench/parallel_hydrogen'
if (New-Item -ItemType Directory -Path $work -ErrorAction Stop) {
    Copy-Item -Path "$chapter/boilerplates/*.py" -Destination $work
}
```

Keep the file names. Run each command after you finish that starter.
The first two commands should raise `NotImplementedError` on untouched files.

```powershell
uv --cache-dir .uv-cache run python "$chapter/check_learner.py" torch "$work/parallel_hydrogen_torch_starter.py"
uv --cache-dir .uv-cache run python "$chapter/check_learner.py" numpy "$work/parallel_hydrogen_numpy_starter.py"
uv --cache-dir .uv-cache run python "$chapter/check_learner.py" study "$work/parallel_hydrogen_convergence_starter.py"
```

The [checker](check_learner.py) imports the file you name. It supplies the
shared statistics module and the Chapter 2 imports. The first two commands
compare three chains with scalar runs at α = 0.7 and 1.0. Temporarily return
an incorrect radius to confirm that the check fails. Restore the correct
formula. The study command runs your own experiment.

## Run the supplied solutions

The CPU exercises use the existing project dependencies. Run the following
commands from the repository root. Use `--workers 1` for the serial baseline.

```powershell
$chapter = '07_quantum_monte_carlo/03_parallel_hydrogen_vmc'
uv --cache-dir .uv-cache run python "$chapter/solutions/parallel_hydrogen_torch_solution.py"
uv --cache-dir .uv-cache run python "$chapter/solutions/parallel_hydrogen_numpy_solution.py" --workers 4
uv --cache-dir .uv-cache run python "$chapter/solutions/parallel_hydrogen_convergence.py" --output workbench/parallel-study.md
uv --cache-dir .uv-cache run pytest -q "$chapter/tests"
```

Omit `--output` to regenerate the chapter's `VALIDATION.md`. The supplied
tests check reference implementations. The timing report uses longer runs
than the example programs. Timings depend on the machine and system load.

## Optional MPI exercise

MPI gives each process a rank. Use the same four chain IDs for all runs.
First predict how ranks will share the chains with three processes.

Complete the [MPI starter](boilerplates/parallel_hydrogen_mpi_starter.py)
in your work directory. Use the NumPy worker that calls the Chapter 2
sampler. The checker tests the round-robin assignment and the returned
summaries against the serial sampler.

On Windows AMD64 the optional `mpi` group provides mpi4py and Intel MPI.
Run the learner check on three local ranks.

```powershell
$chapter = '07_quantum_monte_carlo/03_parallel_hydrogen_vmc'
$work = 'workbench/parallel_hydrogen'
uv --cache-dir .uv-cache run --group mpi python -c "from mpi4py import MPI; print(MPI.Get_library_version())"
uv --cache-dir .uv-cache run --group mpi .venv\Library\bin\mpiexec.exe -localonly -n 3 .venv\Scripts\python.exe "$chapter/check_learner.py" mpi "$work/parallel_hydrogen_mpi_starter.py"
```

Then compare the supplied solution with the serial calculation.

```powershell
foreach ($ranks in 1, 2, 3, 4) {
    uv --cache-dir .uv-cache run --group mpi .venv\Library\bin\mpiexec.exe -localonly -n $ranks .venv\Scripts\python.exe "$chapter/solutions/parallel_hydrogen_mpi.py" --check
}
```

On Linux, use a compatible site MPI runtime and launcher. One example on
a machine with `mpiexec` is

```bash
uv run --group mpi mpiexec -n 2 .venv/bin/python 07_quantum_monte_carlo/03_parallel_hydrogen_vmc/solutions/parallel_hydrogen_mpi.py --check
```

Rank zero checks all chain summaries against a fresh serial calculation.
Remove `--check` before timing. A local run tests message passing. Measuring
network costs requires more than one node. See the
[mpi4py installation guide](https://mpi4py.readthedocs.io/en/stable/install.html).

## Completion criteria

- Explain why the time loop stays sequential within each chain.
- Recover the scalar block means and acceptance rates with your own files.
- Verify that the same four chains give identical NumPy summaries on 1, 2
  and 4 workers. Identify one cause of a false precision gain.
- Report the energy and radius with separate error bars. Inspect block sizes.
- Compare one job with repeated jobs on a persistent pool.
- Explain why changing the number of workers leaves the trial-state error intact.

Next, add a second electron and Coulomb repulsion in helium VMC. Keep one
six-coordinate configuration per walker. Revisit exchange symmetry and the
spin singlet before sampling the interacting state.
