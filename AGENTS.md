# Slurm jobs

Preserve the user's commented launch commands and usage notes in Slurm
scripts, including the examples at the bottom. Update flags and paths in
place when the interface changes. If scripts are consolidated, carry their
examples over to the replacement launcher.

Include both email directives in the `#SBATCH` header of every new Slurm job
`.sh` file, including scripts packaged with experiment probes.

```bash
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=e1121685@u.nus.edu
```
