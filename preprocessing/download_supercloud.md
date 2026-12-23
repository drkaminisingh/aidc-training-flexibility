# Obtaining the MIT Supercloud data

1. Get the MIT Supercloud dataset described in S. Samsi et al., "The MIT Supercloud dataset," IEEE HPEC 2021,
   doi:10.1109/HPEC49654.2021.9622850. [AUTHORS: add the download link and dataset version you used.]
2. Accept its licence (CC BY-NC-ND 4.0). Do not commit the data, or anything derived from it, to this repository.
3. Aggregate the GPU and node traces to a 5-minute table with one row per interval and the columns
   - `timestamp` (start of the 5-min interval),
   - `utilization_gpu_pct` (mean GPU utilization, %),
   - `total_load_w` (facility power, W).
   [AUTHORS: describe the aggregation from the raw traces to this table, or add the script that does it.]
4. The paper uses the 52 complete days between 12 March and 17 September 2021. `build_inputs.py` keeps only days
   with all 288 intervals and prints any it leaves out.
