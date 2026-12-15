# Working on MarineMammalBench

- Write project code and manifests as UTF-8 with LF. Keep Python 3.10 compatibility for the compute image. Normalize UTC fractional seconds and the Z suffix before using `datetime.fromisoformat` in 3.10. Retain the source timestamp and verify offsets before joining days.
- Use plain Python primitives, dictionaries with string keys, lists and tensors in new PyTorch checkpoint contracts. Convert counters to plain dictionaries. Check a restricted `weights_only=True` reload and the exact next learning rate before scaling a run.
- Use explicit `np.int64` for nanosecond grids, offsets and their synthetic test oracles. NumPy 1.x defaults to 32-bit integers on Windows and a 2.5-second axis can overflow.
- Test a source snapshot with `python -m pytest tests/mmb`. Include JSON contracts and `mmb/listener.html` in the snapshot. The tests use generated inputs.
- Freeze source identities and roles before any windowing. Bind a score to its signed selection, exact input order, model weights and prediction digest. A different group, grid or measurement denominator needs a separate row. Keep a failed run's completed receipts for selective retries.
- Keep evaluation targets out of model-selection inputs. Bootstrap by the independent recording unit for that task, retaining undefined replicates in the counts. Calibrate thresholds on source data alone. Distinguish a released encoder from a model trained or selected on the downstream archive.
- Keep restricted recordings, manifests, permissions, predictions and all derived summaries outside Git. Only use owner-approved sites for these inputs. A mixed ranking inherits the restrictions of all its components.
- For a tensor digest, specify the numeric type and hash its C-order bytes. Transposed encoder outputs can be noncontiguous even after a copy to CPU. Include a strided test case when the digest gates an expensive run.
- Validate the delivered archive hierarchy before declaring a source inventory complete. Handle nested ZIP files with bounded scratch and depth, verify embedded checksums, and require nonempty expected partitions.
- On a shared background recording, verify the original operating point from raw logits before drawing a curve. Average rates across fitted heads using each head's actual duration. Replaying the same recording does not add new hours of exposure.
- When expanding receipt fields into mmb.io.log, keep stage and utc reserved. Pass a receipt as a nested object when its keys can overlap event metadata.
- Exercise the JSON round trip of statistical decisions with actual NumPy interval bounds. Convert NumPy comparison results to native booleans and keep undefined decisions as null.
