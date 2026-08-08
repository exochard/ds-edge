## Benchmarking

Here we collect prefill and generation speed obtained with different hardware.

Run `ds4-bench` as:

```
./ds4-bench \
  -m ds4flash.gguf \
  --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 2048 \
  --ctx-max 65536 \
  --step-incr 2048 \
  --gen-tokens 128
```

For the RTX 4060 Ti 16 GB target, append every sweep to the dedicated ledger
instead of overwriting earlier measurements:

```sh
./ds4-bench \
  -m ds4flash.gguf \
  --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 2048 --ctx-max 65536 --step-incr 2048 \
  --gen-tokens 128 --ssd-streaming \
  --csv-append speed-bench/rtx_4060_ti_16gb.csv
```

The append format includes the run ID, model, backend, quality mode, and
streaming mode in addition to the normal throughput columns. The human-readable
interpretation and hardware details belong in [`BENCHMARKS.md`](../BENCHMARKS.md).

The benchmark also registers every frontier automatically in the repository
`BENCHMARKS.csv` and appends a run section to `BENCHMARKS.md`. Test commands in
`make test` use `tools/record_test.py` to register their pass/fail status and
duration as well.

Provide PR including your numbers if your hardware was not already tested.
Call the benchmark csv file something like `m3_max.csv` or alike, so that
it is clear what hardware was used for the benchmark.

To generate an SVG graph from a CSV file:

```
python3 speed-bench/plot_speed.py speed-bench/m3_max.csv --title "M3 Max t/s"
```

The script uses only the Python standard library. By default it writes a file
next to the CSV using the `_ts.svg` suffix, such as `speed-bench/m3_max_ts.svg`.
