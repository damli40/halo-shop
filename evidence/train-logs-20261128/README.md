# Training logs for the two fine-tunes (28 Nov 2026)

These are the logs of the two training runs behind the carry-over test
(`../eval-carryover-20261128-092528/`). They were copied on 29 Nov 2026 from the Modal volume
`halo-shop-outputs`, where the runs wrote them. No file was edited. Model weights are not included.

Look first at the table. It answers one question: did the check fine-tune and its control get the
same amount of training?

| | warm-sft (trained to check) | format-sft (control) | Where to find it |
|---|---:|---:|---|
| Worked examples | 400 | 400 | `sft.log` |
| Training steps | 50 | 50 | `trainer_state-checkpoint-50.json`, `global_step` |
| Passes over the data (epochs) | 2 | 2 | same file, `epoch` |
| Batch size x gradient accumulation | 4 x 4 | 4 x 4 | `../../configs/*-sft.yaml` |
| Learning rate | 1e-4, cosine | 1e-4, cosine | same configs, and each step in `log_history` |
| LoRA rank / alpha | 32 / 64 | 32 / 64 | `adapter_config.json` |
| Assistant tokens trained on (answers and tool calls) | 110,900 | 99,724 | `num_unmasked_output_tokens_seen` |
| All tokens processed | 538,354 | 526,190 | `num_attended_tokens_seen` |
| Final training loss | 0.0161 | 0.0077 | last entry of `log_history` |

So the two runs had the same number of examples and the same number of steps. Two differences
remain, and a reader should know them:

- The check fine-tune trained on about 11% more assistant tokens (110,900 against 99,724). That
  count covers every assistant turn, tool calls included. We did not measure why it is higher.
- The control ended at about half the training loss, so its examples were easier to fit.

Files, per run: `sft.log` (the trainer's own log), `trainer_state-checkpoint-50.json` (loss and
token counts at every step), `adapter_config.json` (the adapter's settings) and `result-*.json`
(the job's summary).
