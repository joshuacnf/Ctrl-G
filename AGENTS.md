# Slurm jobs

Include both email directives in the `#SBATCH` header of every new Slurm job
`.sh` file, including scripts packaged with experiment probes.

```bash
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=e1121685@u.nus.edu
```
