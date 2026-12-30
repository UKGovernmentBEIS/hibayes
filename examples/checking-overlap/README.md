# Checking overlap before comparing models

Can the data tell these models apart, or are the priors deciding? Four small
simulated designs in which every model is equally good:

| Step | Design | What it shows |
|---|---|---|
| `step1-split-tasks/` | Two pairs of models that never ran the same task | Every diagnostic passes, and the comparison is confidently wrong |
| `step2-one-link/` | The same runs plus one that links the two halves | One shared run is hardly better than none |
| `step3-three-factors/` | Every pair of models shares every task, but no (task, scaffold) | Factors need checking jointly, not one at a time |
| `step4-latin-square/` | The same overlap table as step 3 | No shared settings doesn't always mean the comparison is lost |

`model_overlap` in `custom_processors.py` counts the settings each pair of
models shares. `model_gaps` in `custom_communicators.py` reports every pairwise
gap under the default priors and under wider ones. The data in `data/` come
from `simulate.py`.

Run a step from its directory (under a minute on a laptop CPU):

```bash
uv run hibayes-full --config files/config.yaml --out .output
```

The walkthrough is in the docs:
[`docs/examples/checking-overlap.qmd`](../../docs/examples/checking-overlap.qmd).
