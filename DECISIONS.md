# Decisions

Engineering choices for Slice A, with reasoning. Kept as a running log.

## Reproduce the published baseline before building anything new
Slice A's only goal is to get TrajAirNet's reported ADE/FDE to reproduce on a small subset. If a known, published result can't be reproduced, that's a problem worth finding in week one — not after weeks of custom modelling built on a broken foundation.

## Google Colab over local GPU
Chose Colab (free T4) rather than local setup or paid hardware. Reason: at this stage the project is unproven, so it wasn't worth investing in hardware before confirming the baseline reproduces. Colab also ships a working PyTorch + CUDA, which sidesteps most environment setup. Trade-off accepted: free-tier sessions time out (~90 min idle / ~12 h max), which is fine for the `7days1` subset but not for the full `111_days` run. Revisit (Kaggle / Colab Pro / persistent machine) only if this becomes the committed flagship.

## Did NOT use the upstream `requirements.txt`
The repo's `requirements.txt` is a conda spec from 2022 with pinned old builds that don't resolve on current Colab. Instead: kept Colab's working torch/CUDA and installed only the extra packages the code imports (`natsort`, plus PyTorch Geometric wheels matched to the installed torch build). This avoids fighting a stale dependency lock and is the standard way to run an old research repo on a modern runtime.

## Start with `7days1`, not `111_days`
`7days1` is a one-week subset; `111_days` is the full multi-GB dataset. Reasons for starting small: (1) the pipeline should be proven end-to-end on a fast subset before committing to a long run; (2) the full dataset won't finish inside a free-Colab session. The paper reports per-subset numbers for 7Days-1..4, so `7days1` is directly comparable to a published figure.

## Downloaded the subset directly from figshare, via Google Drive
The bulk KiltHub download (`ndownloader/articles/...`) returned a 0-byte zip. Switched to the figshare file explorer on the TrajAir dataset page and pulled `7days1.zip` alone. The Colab upload widget also failed (rendered a broken/empty state), so the file was placed in Google Drive and copied into the runtime by mounting Drive. Lesson recorded: for these data repositories, per-file download + Drive mount is more reliable than the one-shot bulk `wget`.

## Constant-velocity model as the floor
Added a dependency-light (numpy-only) constant-velocity baseline that does no learning: extend the last observed velocity in a straight line. It gives a floor that any learned model must beat, and it doesn't import the repo, so it can't be broken by the repo's environment. Note: it uses a simpler evaluation scheme than the paper's constant-velocity row, so its number is not expected to match the paper's exactly — the protocol is stated alongside the number.
