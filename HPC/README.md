# Benchmarking eCP-FS on the ITU HPC

Code and results for the eCP-FS benchmarks (ITU MSc project, supervisor Omar Shahbaz Khan).
Everything runs as Slurm jobs on one node (`cn8`), one core, one thread, one job at a time.
Always submit from this folder (`cd` into it first): the jobs find the scripts and patches next to them.
Paths such as `/home/ahmh/...` belong to the author's home directory and must be changed for other users.

## Files

| File | What it does |
|---|---|
| `install_ecpfs.job` | builds the environment `~/ecp_env` with eCP-FS 0.9.101 and runs a small test |
| `download_datasets.job` | downloads the four VIBE datasets into `~/vibe_data` (about 45 GB) |
| `standalone_benchmark.py` | builds one index and measures search speed, recall, cold/warm passes, I/O and CPU |
| `standalone_benchmark.job` | the full stand-alone run: all cluster sizes, budgets 3 to 800 MB, cache limits (array 0-3 = ccnews, imagenet, laion, msmarco) |
| `install_vibe.job` | builds `~/vibe_env` (Faiss, hnswlib) and VIBE at commit d2c94d4, applies `vibe_hnswlib.patch` |
| `add_ecpfs_to_vibe.job` | makes VIBE able to run eCP-FS (applies `vibe_ecpfs.patch`) |
| `vibe_faiss_ivf.job` | Faiss IVF-Flat through VIBE |
| `vibe_hnswlib.job` | hnswlib through VIBE on CCNews, ImageNet and LAION |
| `vibe_hnswlib_msmarco.job` | hnswlib through VIBE on MS MARCO, M = 16 only |
| `vibe_ecpfs.job` | eCP-FS through VIBE |
| `collect_vibe_results.job`, `collect_vibe_results.py` | collect all VIBE results into `~/vibe_results.csv` |
| `summarize_standalone.py` | prints the stand-alone result tables |
| `plot_standalone_figures.py` | draws the cluster-size figure and the limited-cache / cold-start figure |
| `plot_protocol_figure.py` | draws the protocol diagram |
| `vibe_ecpfs.patch`, `vibe_hnswlib.patch` | the only changes made to VIBE |

## Run order

Stand-alone run:
```
sbatch install_ecpfs.job
sbatch download_datasets.job
sbatch standalone_benchmark.job
```
Output: `~/ecp_results/all_<dataset>_C<KB>kb*.jsonl`, plus meta, leaf-size and per-query files.

VIBE comparison (same node, jobs must not overlap; chain them with `--nodelist=cn8 --dependency=afterany:<jobid>`):
```
sbatch install_vibe.job
sbatch add_ecpfs_to_vibe.job
sbatch vibe_faiss_ivf.job
sbatch vibe_ecpfs.job
sbatch vibe_hnswlib.job
sbatch vibe_hnswlib_msmarco.job
sbatch collect_vibe_results.job
```
VIBE settings: all 1000 queries, k = 100, 5 runs per setting, best run reported.

## Results and figures

- `results/standalone/`: the raw stand-alone results (per-setting `.jsonl`, meta and leaf-size files), `all_results_summary.csv` (one row per setting) and the LaTeX tables.
- `results/vibe/`: `vibe_results.csv` (one row per setting for eCP-FS, Faiss IVF-Flat and hnswlib), `jobs_all.csv` and `jobs_summary.csv` (job times) and the LaTeX tables.
- `figures/`: the finished figures as PDF and PNG.

Regenerate tables and figures (needs python3, numpy, matplotlib):
```
cd results/standalone && python3 ../../summarize_standalone.py
python3 plot_standalone_figures.py results/standalone figures
cd figures && python3 ../plot_protocol_figure.py
```

## Versions

eCP-FS 0.9.101, VIBE commit `d2c94d4`, Faiss (CPU) 1.16.0, hnswlib 0.8.0; node `cn8` (2x AMD EPYC 7742, about 250 GB RAM).

## Notes

- Figure 2 (leader selection strategies) comes from separate runs on a laptop and is not produced by these scripts. The script for the VIBE figure (Figure 5) was not saved; its data is `results/vibe/vibe_results.csv`.
- Recall: stand-alone = overlap of identifiers; VIBE results = distance rule (distance <= true 100th distance + 1e-3).
- The datasets (tens of GB) and the raw VIBE result files are not in this repository.
