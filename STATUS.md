# Status

Phase 0, dataset access: work that needs no images is done. **Blocked on Manga109 access.**

## Done

- Repo scaffold, COO loader, evaluation script, demo shell.
- Dataset facts confirmed from the paper's Table 1 and by counting the annotations.

## Numbers

No model has been run. These come from the annotations.

| Split | Volumes | Images | Regions | Links |
|---|---|---|---|---|
| train | 89 | 8,763 | 50,064 | 1,923 |
| val | 10 | 890 | 4,636 | 161 |
| test | 10 | 949 | 6,765 | 177 |
| total | 109 | 10,602 | 61,465 | 2,261 |

- The test split has 6,576 words once linked fragments are joined.
- Perfect regions and text with no links scores 95.93 end-to-end Hmean on test. So linking can add at most 4.07 points on top of perfect earlier stages.

Checks on the evaluation script:

- Ground truth scored against itself gives 100 on every metric.
- Detection P/R/H equals the authors' `MTSv3/COO_eval` script to three decimals on three sets of synthetic jittered boxes over the test split. This was a one-off check and is not in the repo.
- Test links equal the authors' M4C link file on every page.

## Blocked

Manga109 access, checked 2026-12-25:

- This machine has no Hugging Face token and no copy of the images.
- The app's built-in browser is signed out of Hugging Face.
- **Not checked:** the account signed in to Chrome. Its tabs could not be read.

## Decisions needed

- Apply for https://huggingface.co/datasets/hal-utokyo/Manga109, or confirm access already exists.
